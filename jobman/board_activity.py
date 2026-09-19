"""Identity-bound workload telemetry for dashboard presentation only.

These local receipts never change external claims or scheduler state. Consumers
must explicitly opt in; scheduling continues to use its own adapter evidence.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

RECEIPT_NAME = 'board-workload-observations.json'
MAX_DETAIL_CHARS = 120_000  # The board accepts at most 131,072 encoded detail characters.
MAX_BYTES = 2_000_000
MAX_RUNS = 128
ACTIVE_STATES = {'LAUNCHING', 'RUNNING', 'UNKNOWN'}
RUN_KEYS = ('run_id', 'experiment_id', 'shard_id', 'resource_id', 'tpu_name', 'zone', 'created_at')


def _time(value, now):
    return type(value) in (int, float) and math.isfinite(value) and 0 < value <= now


def _read(path):
    try:
        with path.open() as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data.encode()) > MAX_BYTES:
            return []
        value = json.loads(data)
        rows = value.get('runs', []) if isinstance(value, dict) else []
        return [row for row in rows[:MAX_RUNS] if isinstance(row, dict)] if isinstance(rows, list) else []
    except (OSError, ValueError, RecursionError):
        return []


def _safe_text(value, limit=500):
    from jobman.board_inspection import sanitize_log
    return sanitize_log(value)[:limit] if isinstance(value, str) else None


def _processes(value):
    return [{key: item[key] for key in ('pid', 'kind') if key in item
             and (key == 'pid' or item[key] in {'trainer', 'inference', 'evaluator', 'preparing'})}
            for item in value[:256] if isinstance(item, dict)
            and type(item.get('pid')) is int and item['pid'] > 0] if isinstance(value, list) else []


def _detail(value, run_id, seen, *, now):
    result = {'run_id': run_id, 'observation_time': seen}
    for key in ('phase', 'run_kind', 'runtime_phase', 'observation_error', 'runtime_failure'):
        if isinstance(value.get(key), str):
            result[key] = _safe_text(value[key])
    for key in ('assigned_work_active', 'canonical_progress'):
        if type(value.get(key)) is bool:
            result[key] = value[key]
    if isinstance(value.get('processes'), list):
        result['processes'] = _processes(value['processes'])
    progress = value.get('progress')
    if isinstance(progress, dict):
        result['progress'] = {key: progress.get(key) if type(progress.get(key)) is int
                              and progress[key] >= 0 else None for key in ('completed', 'total')}
        stamp = value.get('progress_observed_at', seen)
        result['progress_observed_at'] = stamp if _time(stamp, seen if _time(seen, now) else now) else None
    # Preserve worker evidence with its own source clock, excluding commands,
    # environment, claim credentials, file paths and unbounded log output.
    from jobman.board_inspection import MAX_LOG_BYTES, _observed_wandb, capture_worker_inspection
    if isinstance(value.get('log_tail'), str):
        result['log_tail'] = _safe_text(value['log_tail'][-MAX_LOG_BYTES:], MAX_LOG_BYTES)
        stamp = value.get('log_observed_at', seen)
        result['log_observed_at'] = stamp if _time(stamp, now) else None
    result['wandb_urls'] = _observed_wandb(value)
    workers = value.get('workers')
    if isinstance(workers, list):
        result['workers'] = []
        for worker in capture_worker_inspection(workers):
            if not isinstance(worker, dict):
                continue
            clean = {key: worker[key] for key in ('index', 'observed_at')
                     if type(worker.get(key)) in (int, float)}
            for key in ('assigned_work_active', 'device_idle'):
                if type(worker.get(key)) is bool:
                    clean[key] = worker[key]
            if isinstance(worker.get('boot_id'), str):
                clean['boot_id'] = worker['boot_id'][:128]
            clean['processes'] = _processes(worker.get('processes'))
            clean['wandb_urls'] = worker.get('wandb_urls', [])
            if isinstance(worker.get('log_tail'), str):
                clean['log_tail'] = worker['log_tail']
            if isinstance(worker.get('device_pids'), list):
                clean['device_pids'] = [pid for pid in worker['device_pids'][:256]
                                       if type(pid) is int and pid > 0]
            result['workers'].append(clean)
    for key in ('previous_progress',):
        previous = value.get(key)
        if isinstance(previous, dict):
            result[key] = {name: previous.get(name) if type(previous.get(name)) in (int, float)
                           and math.isfinite(previous[name]) else None
                           for name in ('completed', 'total', 'observed_at')}
    for key in ('progress_delta', 'last_progress_change_at'):
        if type(value.get(key)) in (int, float):
            result[key] = value[key]
    if isinstance(value.get('boot_id'), str):
        result['boot_id'] = value['boot_id'][:128]
    # A multiworker log capture must fit the board's existing detail parser.
    # Trim the largest diagnostic lists/tails first; retain timestamps and counters.
    sources = [result, *result.get('workers', [])]
    while len(json.dumps(result)) > MAX_DETAIL_CHARS:
        candidates = [(source, key) for source in sources
                      for key in ('log_tail', 'processes', 'device_pids')
                      if isinstance(source.get(key), (str, list)) and len(source[key]) > 1]
        if not candidates:
            break
        source, key = max(candidates, key=lambda item: len(json.dumps(item[0][item[1]])))
        value = source[key]
        source[key] = value[-len(value) // 2:] if isinstance(value, str) else value[:len(value) // 2]
    return result


def publish_workload_observation(database, run, resource_identity, *, state,
                                  detail, observed_at, error=None):
    """Publish one completed read-only probe, preserving its actual source time."""
    now = time.time()
    if (not resource_identity or run.get('state') not in ACTIVE_STATES
            or state not in {'RUNNING', 'UNKNOWN'} or not isinstance(detail, dict)
            or (not error and not _time(observed_at, now))
            or (observed_at is not None and not _time(observed_at, now))
            or any(resource_identity.get(key) != run.get(key) for key in ('tpu_name', 'zone'))):
        return False
    temporary = None
    try:
        identity = {key: run.get(key) for key in RUN_KEYS}
        row = dict(identity, resource_identity=resource_identity, attempted_at=now,
                   observed_at=observed_at, state=state,
                   detail=_detail(detail, run['run_id'], observed_at, now=now))
        if error:
            row['error'] = _safe_text(error)
            row['state'] = 'UNKNOWN'
            row['detail'] = {'run_id': run['run_id'], 'observation_time': None,
                             'observation_error': row['error']}
        path = Path(database.root) / RECEIPT_NAME
        with (path.parent / 'board-workload-observations.lock').open('a') as lock:
            os.chmod(lock.name, 0o600)
            fcntl.flock(lock, fcntl.LOCK_EX)
            if database.resource_observation_identity(run['resource_id']) != resource_identity:
                return False
            rows = _read(path)
            previous = next((item for item in rows
                if all(item.get(key) == run.get(key) for key in RUN_KEYS)
                and item.get('resource_identity') == resource_identity), None)
            if previous and not error and (previous.get('observed_at') or 0) > observed_at:
                return False
            clean = row['detail']
            boots = [(worker.get('index'), worker.get('boot_id')) for worker in clean.get('workers', [])]
            if boots and all(type(index) is int and isinstance(boot, str) and boot for index, boot in boots):
                clean['boot_id'] = hashlib.sha256(json.dumps(sorted(boots)).encode()).hexdigest()
            old = previous.get('detail', {}) if previous and previous.get('resource_identity') == resource_identity else {}
            current_progress, old_progress = clean.get('progress', {}), old.get('progress', {})
            # A failed SSH check or bounded tail without a counter is not a reset.
            # Retain the last measurement with its source time, never its active flags.
            if (type(current_progress.get('completed')) is not int
                    and type(old_progress.get('completed')) is int
                    and _time(old.get('progress_observed_at'), now)
                    and old['progress_observed_at'] >= run['created_at']
                    and current_progress.get('total') in (None, old_progress.get('total'))):
                clean['progress'] = current_progress = dict(old_progress)
                clean['progress_observed_at'] = old['progress_observed_at']
            if (not error and clean.get('boot_id') and clean['boot_id'] == old.get('boot_id')
                    and type(current_progress.get('completed')) is int
                    and type(old_progress.get('completed')) is int
                    and current_progress.get('total') == old_progress.get('total')
                    and _time(old.get('progress_observed_at'), clean.get('progress_observed_at') or 0)
                    and old['progress_observed_at'] < clean['progress_observed_at']):
                delta = current_progress['completed'] - old_progress['completed']
                if delta > 0:
                    clean.update(previous_progress=dict(old_progress, observed_at=old['progress_observed_at']),
                                 progress_delta=delta, last_progress_change_at=clean['progress_observed_at'])
            # Keep a previously verified increase across unchanged samples. Its
            # original change time still ages out in the board's progress window.
            if (not error and 'progress_delta' not in clean and clean.get('boot_id')
                    and clean['boot_id'] == old.get('boot_id')
                    and current_progress == old_progress
                    and type(old.get('progress_delta')) is int and old['progress_delta'] > 0
                    and _time(old.get('last_progress_change_at'), now)
                    and isinstance(old.get('previous_progress'), dict)):
                for key in ('previous_progress', 'progress_delta', 'last_progress_change_at'):
                    clean[key] = old[key]
            rows = [item for item in rows if item.get('run_id') != run['run_id']]
            rows.append(row)
            rows.sort(key=lambda item: item.get('attempted_at', 0), reverse=True)
            rows = rows[:MAX_RUNS]
            while True:
                payload = json.dumps({'schema_version': 1, 'observed_at': now, 'runs': rows}, allow_nan=False)
                if len(payload.encode()) <= MAX_BYTES:
                    break
                if len(rows) <= 1:
                    return False
                rows.pop()
            with tempfile.NamedTemporaryFile(mode='w', dir=path.parent,
                    prefix='.board-workload-observations-', delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
            temporary = None
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def merge_workload_observations(database, runs, *, now):
    """Overlay display copies only; never renew evidence or revive terminal runs."""
    rows = {row.get('run_id'): row for row in _read(Path(database.root) / RECEIPT_NAME)}
    result = []
    for original in runs:
        run = dict(original)
        result.append(run)
        row = rows.get(run['run_id'])
        if (run.get('state') not in ACTIVE_STATES or not row
                or any(row.get(key) != run.get(key) for key in RUN_KEYS)
                or not _time(row.get('attempted_at'), now)
                or row['attempted_at'] < (run.get('observed_at') or 0)
                or row.get('state') not in {'RUNNING', 'UNKNOWN'}
                or not isinstance(row.get('detail'), dict)
                or row.get('resource_identity') != database.resource_observation_identity(run['resource_id'])):
            continue
        seen = row.get('observed_at')
        if not row.get('error') and (not _time(seen, now) or seen < (run.get('observed_at') or 0)
                                     or seen < run['created_at']):
            continue
        try:
            old_detail = json.loads(run.get('detail') or '{}')
        except (ValueError, TypeError):
            old_detail = {}
        detail = _detail(row['detail'], run['run_id'], seen, now=now)
        if (isinstance(old_detail, dict) and old_detail.get('run_id', run['run_id']) == run['run_id']
                and not isinstance(detail.get('progress'), dict)
                and isinstance(old_detail.get('progress'), dict)):
            old_seen = old_detail.get('progress_observed_at', old_detail.get('observation_time'))
            if _time(old_seen, now) and old_seen >= run['created_at']:
                detail['progress'] = old_detail['progress']
                detail['progress_observed_at'] = old_seen
        run['state'] = row['state']
        run['observed_at'] = seen if not row.get('error') else row['attempted_at']
        run['detail'] = json.dumps(detail)
        run['activity_observer'] = {'source': 'independent-worker-observer',
                                   'attempted_at': row['attempted_at'], 'observed_at': seen,
                                   'error': row.get('error')}
    return result
