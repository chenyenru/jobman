"""Minimal controller-local worker evidence for the control board.

Workload adapters publish their existing probes here. This module has no cloud,
SSH, scheduler, workload action, or artifact-storage path. Receipts are diagnostic
only; launch/takeover adapters must still perform their own fresh safety checks.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import uuid


RECEIPT_NAME = "board-worker-observations.json"
MAX_RECEIPT_BYTES = 2_000_000
MAX_WORKERS = 256
_ERROR_MESSAGES = {
    "PROBE_PENDING": "Worker probe in progress or did not complete.",
    "DEVICE_UNVERIFIED": "Device ownership could not be verified.",
    "PROCESS_UNCLASSIFIED": "An unknown or inaccessible process requires a workload adapter.",
    "SSH_FAILED": "Worker SSH observation failed.",
    "SSH_TIMEOUT": "Worker SSH observation timed out.",
    "INVALID_RESPONSE": "Worker response was invalid.",
}


def begin_worker_observation(database, resource: dict, *, workers_expected: int,
                             indexes: list[int]) -> dict | None:
    """Invalidate affected workers before I/O; an interrupted probe stays unknown."""
    try:
        identity = database.resource_observation_identity(resource["resource_id"])
        if not identity or any(identity.get(key) != resource.get(key)
                               for key in ("tpu_name", "zone", "accelerator")):
            return None
        if resource.get("project") is not None and identity.get("project") != resource["project"]:
            return None
        identity = dict(identity, _board_probe_token=uuid.uuid4().hex)
        now = time.time()
        published = publish_worker_observations(database, resource["resource_id"], identity,
            workers_expected=workers_expected, workers=[{
                "index": index, "observed_at": now,
                "error": "Worker probe in progress or did not complete.",
                "error_code": "PROBE_PENDING",
            } for index in indexes])
        return identity if published else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # Display diagnostics must not interrupt workload recovery.
        return None


def _worker(value: dict, expected: int) -> dict:
    index = value.get("index", value.get("worker_index"))
    observed_at = value.get("observed_at")
    if (type(index) is not int or not 0 <= index < expected
            or type(observed_at) not in (int, float) or not math.isfinite(observed_at)
            or observed_at <= 0 or observed_at > time.time()):
        raise ValueError("Invalid worker identity or observation time")
    result = {"index": index, "observed_at": observed_at}
    if value.get("error"):
        code = value.get("error_code")
        code = code if isinstance(code, str) and code in _ERROR_MESSAGES else "PROBE_PENDING"
        result["error_code"] = code
        result["error"] = _ERROR_MESSAGES[code]
    # Only counts/PIDs, a strict kernel-resolved executable path, and boot
    # identity reach the board, never command lines, tokens, launcher contexts,
    # environment variables, or raw worker payloads.
    processes = value.get("processes")
    pids = value.get("device_pids")
    if isinstance(processes, list):
        result["processes"] = []
        for item in processes[:4096]:
            if not (isinstance(item, dict)
                    and type(item.get("pid")) is int and item["pid"] > 0):
                result["processes"].append({})
                continue
            process = {"pid": item["pid"]}
            executable = item.get("executable")
            if (isinstance(executable, str) and len(executable) <= 512
                    and re.fullmatch(r"/[ -~]{0,511}", executable)):
                process["executable"] = executable
            units = item.get("systemd_units")
            if (isinstance(units, list) and len(units) <= 8
                    and all(isinstance(unit, str) and len(unit) <= 256
                            and unit.endswith(".service")
                            and re.fullmatch(r"[ -~]+", unit) for unit in units)):
                process["systemd_units"] = units
            ancestors = item.get("ancestors")
            if isinstance(ancestors, list) and len(ancestors) <= 6:
                safe_ancestors = []
                for ancestor in ancestors:
                    if not isinstance(ancestor, dict):
                        break
                    ancestor_executable = ancestor.get("executable")
                    if not (isinstance(ancestor_executable, str) and len(ancestor_executable) <= 512
                            and re.fullmatch(r"/[ -~]{0,511}", ancestor_executable)):
                        break
                    safe_ancestor = {"executable": ancestor_executable}
                    ancestor_units = ancestor.get("systemd_units")
                    if (isinstance(ancestor_units, list) and len(ancestor_units) <= 8
                            and all(isinstance(unit, str) and len(unit) <= 256
                                    and unit.endswith(".service")
                                    and re.fullmatch(r"[ -~]+", unit) for unit in ancestor_units)):
                        safe_ancestor["systemd_units"] = ancestor_units
                    safe_ancestors.append(safe_ancestor)
                if len(safe_ancestors) == len(ancestors):
                    process["ancestors"] = safe_ancestors
            script_path = item.get("script_path")
            if (isinstance(script_path, str) and len(script_path) <= 512
                    and re.fullmatch(r"/home/[A-Za-z0-9_-]+/\.local/state/jobman/jobs/"
                                     r"[A-Za-z0-9._-]+/attempt-[0-9]+/run\.sh", script_path)):
                process["script_path"] = script_path
            result["processes"].append(process)
    if isinstance(pids, list) and all(type(pid) is int and pid > 0 for pid in pids):
        result["device_pids"] = pids[:4096]
    boot_id = value.get("boot_id")
    if isinstance(boot_id, str) and 0 < len(boot_id) <= 128:
        result["boot_id"] = boot_id
    result["device_idle"] = not value.get("error") and value.get("device_idle", value.get("idle")) is True
    return result


def publish_worker_observations(database, resource_id: str, resource_identity: dict | None,
                                *, workers_expected: int, workers: list[dict]) -> bool:
    """Merge exact worker observations atomically, without renewing older evidence."""
    if resource_identity is None:
        return False
    temporary = None
    probe_token = resource_identity.get("_board_probe_token")
    resource_identity = {key: value for key, value in resource_identity.items()
                         if key != "_board_probe_token"}
    try:
        if type(workers_expected) is not int or not 0 < workers_expected <= MAX_WORKERS:
            return False
        normalized = [_worker(worker, workers_expected) for worker in workers]
        if probe_token:
            normalized = [dict(worker, probe_token=probe_token) for worker in normalized]
        if len({worker["index"] for worker in normalized}) != len(normalized):
            return False
        path = Path(database.root) / RECEIPT_NAME
        with (path.parent / "board-worker-observations.lock").open("a") as lock:
            os.chmod(lock.name, 0o600)
            fcntl.flock(lock, fcntl.LOCK_EX)
            if database.resource_observation_identity(resource_id) != resource_identity:
                return False
            payload = {}
            try:
                if path.stat().st_size <= MAX_RECEIPT_BYTES:
                    payload = json.loads(path.read_text())
            except (FileNotFoundError, ValueError):
                pass
            rows = payload.get("resources", []) if isinstance(payload, dict) else []
            if not isinstance(rows, list):
                rows = []
            previous = next((row for row in rows if isinstance(row, dict)
                             and row.get("resource_id") == resource_id), {})
            existing = (previous.get("workers", [])
                if previous.get("resource_identity") == resource_identity
                and previous.get("workers_expected") == workers_expected else [])
            merged = {worker["index"]: worker for worker in existing
                      if isinstance(worker, dict) and type(worker.get("index")) is int}
            for worker in normalized:
                old = merged.get(worker["index"], {})
                # A completed probe replaces its pending marker even if its
                # source clock is slightly older; real observations otherwise
                # never regress behind newer successfully completed probes.
                if (old.get("error") and not worker.get("error")
                        and old.get("probe_token") != worker.get("probe_token")):
                    continue
                if old.get("error") or worker["observed_at"] >= old.get("observed_at", 0):
                    merged[worker["index"]] = worker
            complete = [merged[index] for index in sorted(merged)]
            if not complete:
                return False
            row = {"resource_id": resource_id, "resource_identity": resource_identity,
                   "workers_expected": workers_expected, "workers": complete,
                   "observed_at": min(worker["observed_at"] for worker in complete)}
            if any(worker.get("error") for worker in complete):
                codes = {worker.get("error_code", "PROBE_PENDING")
                         for worker in complete if worker.get("error")}
                row["error"] = " ".join(_ERROR_MESSAGES.get(code, _ERROR_MESSAGES["PROBE_PENDING"])
                                         for code in sorted(codes))
            rows = [entry for entry in rows if isinstance(entry, dict)
                    and entry.get("resource_id") != resource_id]
            rows.append(row)
            payload = {"schema_version": 1, "observed_at": time.time(), "resources": rows}
            encoded = json.dumps(payload, sort_keys=True)
            if len(encoded.encode()) > MAX_RECEIPT_BYTES:
                return False
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent,
                    prefix=".board-worker-observations-", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(path)
            temporary = None
            return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
