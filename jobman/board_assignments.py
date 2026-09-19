"""Local, reviewable assignment intents. Never touches cloud resources."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import threading
import time
import uuid

from jobman.board import _task_kind


_TERMINAL_JOB_STATES = {'SUCCEEDED', 'FAILED', 'BLOCKED', 'CANCELLED', 'ARCHIVED'}
_ACTIVE_EXTERNAL_STATES = {'LAUNCHING', 'RUNNING', 'UNKNOWN'}


def _native_training_in_flight(experiment):
    """Queued work and retrying attempts are still the same logical job."""
    jobs = list(experiment.get('jobs', []))
    job_id = experiment.get('job_id')
    if job_id and not any(job.get('job_id') == job_id for job in jobs):
        jobs.append({'job_id': job_id, 'role': 'WORKLOAD',
                     'status': experiment.get('jobman_status', 'UNKNOWN')})
    return any(job.get('role') != 'CAPACITY_REQUEST'
               and job.get('status', 'UNKNOWN') not in _TERMINAL_JOB_STATES for job in jobs)


def _confirmed_capacity_owner(resource, snapshot):
    """Presentation group membership and task names never establish ownership."""
    job_id = resource.get('job_id')
    roles = [job.get('role') for experiment in snapshot['experiments']
             for job in experiment.get('jobs', []) if job.get('job_id') == job_id]
    if any(role != 'CAPACITY_REQUEST' for role in roles):
        return False
    reservation = resource.get('reservation')
    if isinstance(reservation, dict):
        return (reservation.get('kind') == 'CAPACITY_HOLD'
                and reservation.get('confirmed') is True
                and reservation.get('job_id', job_id) == job_id)
    # Legacy snapshots may lack the new reservation field; only explicit
    # experiment-job roles are acceptable, never capacity_requests inference.
    return bool(roles) and all(role == 'CAPACITY_REQUEST' for role in roles)


@contextmanager
def request_lock(root):
    with (Path(root) / 'board-assignment-requests.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def read_requests(root):
    path = Path(root) / 'board-assignment-requests.json'
    if not path.exists():
        return {'version': 1, 'requests': []}
    data = json.loads(path.read_text())
    if data.get('version') != 1 or not isinstance(data.get('requests'), list):
        raise ValueError('Invalid assignment request manifest')
    return data


def write_requests(root, payload):
    path = Path(root) / 'board-assignment-requests.json'
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('x') as handle:
            os.chmod(temp, 0o600)
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def identity(resource):
    if resource.get('assignment_identity'):
        return resource['assignment_identity']
    return {key: resource.get(key) for key in (
        'tpu_name', 'generation', 'queue', 'zone', 'region', 'accelerator',
        'jobman_updated_at')}


class AssignmentService:
    def __init__(self, root):
        self.root = root
        self.csrf_token = secrets.token_urlsafe(32)
        self.previews = {}
        self.lock = threading.Lock()

    def choices(self, registry, snapshot):
        states = {row['experiment_id']: row for row in snapshot['experiments']}
        return [{**config.model_dump(), 'experiment_id': config.id,
                 'task_kind': config.task_kind or states.get(config.id, {}).get('task_kind') or _task_kind(config),
                 'lifecycle': states.get(config.id, {}).get('lifecycle', 'UNKNOWN')}
                for config in registry.experiments]

    def evaluate(self, assignments, registry, snapshot):
        if not isinstance(assignments, list) or not 1 <= len(assignments) <= 64:
            raise ValueError('Select between 1 and 64 resources')
        resources = {row['resource_id']: row for row in snapshot['resources']}
        choices = {row['experiment_id']: row for row in self.choices(registry, snapshot)}
        experiment_states = {row['experiment_id']: row for row in snapshot['experiments']}
        seen = set()
        rows = []
        for item in assignments:
            if not isinstance(item, dict) or set(item) != {'resource_id', 'experiment_id'}:
                raise ValueError('Each assignment needs resource_id and experiment_id only')
            rid, eid = item['resource_id'], item['experiment_id']
            if not isinstance(rid, str) or not isinstance(eid, str) or rid in seen:
                raise ValueError('Resource identifiers must be unique strings')
            seen.add(rid)
            resource, experiment = resources.get(rid), choices.get(eid)
            reasons = []
            warnings = []
            if resource is None:
                reasons.append('Resource no longer exists')
            if experiment is None:
                reasons.append('Unknown experiment')
            if resource:
                if resource.get('cloud_freshness') != 'fresh':
                    warnings.append('Cloud observation is stale or unknown; scheduler must refresh before applying')
                if not resource.get('verified_idle'):
                    warnings.append('Device availability is unverified; scheduler must verify all workers before applying')
                reservation = resource.get('reservation') or {}
                reserved_work = reservation.get('kind') in {'WORKLOAD', 'UNKNOWN', 'EXTERNAL_RUN'}
                unconfirmed_hold = (reservation.get('kind') == 'CAPACITY_HOLD'
                                    and not _confirmed_capacity_owner(resource, snapshot))
                if (resource.get('external_run_id') or reserved_work or unconfirmed_hold
                        or (resource.get('job_id') and not _confirmed_capacity_owner(resource, snapshot))):
                    reasons.append('Resource has an existing workload or unknown job owner; no preemption allowed')
            if experiment:
                if experiment.get('task_kind') == 'training':
                    if any(run.get('state') in _ACTIVE_EXTERNAL_STATES
                           for run in experiment_states.get(eid, {}).get('external_runs', [])):
                        reasons.append('Training experiment already has an active or unverified external run')
                    if _native_training_in_flight(experiment_states.get(eid, {})):
                        reasons.append('Training experiment already has an active or unverified native job')
                if experiment['lifecycle'] != 'ACTIVE':
                    reasons.append('Experiment is not active; completed work cannot be rerun here')
                if resource and resource.get('region') not in experiment['allowed_regions']:
                    reasons.append('Region is incompatible')
                if resource and resource.get('accelerator') not in experiment['compatible_accelerators']:
                    reasons.append('Accelerator topology is incompatible')
            rows.append({**item, 'identity': identity(resource) if resource else None,
                         'blocked_reasons': reasons, 'warnings': warnings})
        return rows

    def preview(self, assignments, registry, snapshot):
        rows = self.evaluate(assignments, registry, snapshot)
        token = secrets.token_urlsafe(32)
        expires = time.time() + 120
        with self.lock:
            self.previews = {k: v for k, v in self.previews.items() if v['expires_at'] > time.time()}
            if len(self.previews) >= 256:
                raise ValueError('Too many outstanding previews; retry later')
            self.previews[token] = {'assignments': assignments, 'rows': rows,
                                    'registry_hash': hashlib.sha256(registry.model_dump_json().encode()).hexdigest(),
                                    'expires_at': expires}
        return {'preview_token': token, 'expires_at': expires, 'rows': rows,
                'can_apply': all(not row['blocked_reasons'] for row in rows)}

    def apply(self, token, registry, snapshot):
        if not isinstance(token, str):
            raise ValueError('Invalid preview token')
        with self.lock:
            preview = self.previews.pop(token, None)
        if not preview or preview['expires_at'] <= time.time():
            raise ValueError('Preview expired or already applied; preview again')
        rows = self.evaluate(preview['assignments'], registry, snapshot)
        if (rows != preview['rows'] or any(row['blocked_reasons'] for row in rows)
                or preview['registry_hash'] != hashlib.sha256(registry.model_dump_json().encode()).hexdigest()):
            raise ValueError('Assignments or resource state changed; preview again')
        request = {'request_id': uuid.uuid4().hex, 'status': 'PENDING',
                   'created_at': datetime.now(timezone.utc).isoformat(),
                   'assignments': [{k: v for k, v in row.items() if k not in {'blocked_reasons', 'warnings'}} for row in rows]}
        with request_lock(self.root):
            data = read_requests(self.root)
            pending = {row['resource_id'] for req in data['requests'] if req['status'] == 'PENDING'
                       for row in req['assignments']}
            if pending.intersection(row['resource_id'] for row in rows):
                raise ValueError('A selected resource already has a pending request')
            training_ids = {row['experiment_id'] for row in self.choices(registry, snapshot)
                            if row['task_kind'] == 'training'}
            repeated = {eid for eid in training_ids
                        if sum(row['experiment_id'] == eid for row in rows) > 1}
            # Alternatives are independent pending intents. Applying one must
            # never require simultaneously routing every training candidate.
            requests = []
            remainder = [row for row in request['assignments'] if row['experiment_id'] not in repeated]
            if remainder:
                requests.append(dict(request, assignments=remainder))
            for row in request['assignments']:
                if row['experiment_id'] in repeated:
                    requests.append(dict(request, request_id=uuid.uuid4().hex, assignments=[row]))
            data['requests'].extend(requests)
            write_requests(self.root, data)
        return {'request': requests[0], 'requests': requests}
