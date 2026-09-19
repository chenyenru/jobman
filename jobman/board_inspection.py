"""Bounded, read-only TPU inspection from controller-local evidence.

No log path comes from an HTTP parameter or an observation. Known adapter
layouts use exact filenames beneath the private state directory; symlinks
and non-regular files are rejected without walking or listing directories.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import stat
import time
from urllib.parse import urlsplit

from jobman.board import _activity, _detail_json, _progress, freshness
from jobman.config import infer_num_workers
from jobman.database import Database

MAX_LOG_BYTES = 16_384
MAX_LOG_LINES = 120
MAX_WORKERS = 16
MAX_RUNS = 8
_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}\Z")
_WANDB_RUN = re.compile(r"/[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+/runs/[A-Za-z0-9_-]+/?\Z")
_URL = re.compile(r"https://(?:www\.)?wandb\.ai/[^\s<>\"'\x1b]+")
_SECRET_LINE = re.compile(
    r"(?i)(?:authorization\s*[:=]|\bbearer\s+|\b(?:[A-Z0-9_]*API[_-]?KEY|"
    r"[A-Z0-9_]*TOKEN|[A-Z0-9_]*PASSWORD|[A-Z0-9_]*SECRET|"
    r"PRIVATE[_-]?KEY)\b(?:\s*[\"']?\s*[:=]|\s+)|machine\s+\S+\s+login\s+|"
    r"[?&](?:token|key|signature|x-goog-signature|x-amz-signature)=)"
)
_TOKEN = re.compile(r"\b(?:hf_[A-Za-z0-9]{8,}|gh[pousr]_[A-Za-z0-9]{8,}|"
                    r"sk-[A-Za-z0-9_-]{12,}|ya29\.[A-Za-z0-9_-]+)\b")


def sanitize_log(text: str) -> str:
    """Drop credential-bearing lines before publishing a bounded log excerpt."""
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    text = re.sub(r"-----BEGIN [^-]*PRIVATE KEY-----.*?(?:-----END [^-]*PRIVATE KEY-----|\Z)",
                  "[redacted private key]", text, flags=re.S)
    lines = []
    for line in text.splitlines()[-MAX_LOG_LINES:]:
        if _SECRET_LINE.search(line) or re.fullmatch(r"[A-Za-z0-9+/]{40,}={0,2}", line.strip()):
            lines.append("[redacted credential-bearing line]")
        else:
            lines.append(_TOKEN.sub("[redacted]", line))
    return "\n".join(lines)[-MAX_LOG_BYTES:]


def _wandb_urls(values) -> list[str]:
    links = set()
    for value in values:
        if not isinstance(value, str):
            continue
        for match in _URL.finditer(value[:131072]):
            url = match.group().rstrip(".,);]")
            try:
                parsed = urlsplit(url)
                if (parsed.scheme == "https" and parsed.hostname in {"wandb.ai", "www.wandb.ai"}
                        and not parsed.username and not parsed.password and not parsed.port
                        and _WANDB_RUN.fullmatch(parsed.path)):
                    links.add("https://wandb.ai" + parsed.path.rstrip("/"))
            except ValueError:
                continue
    return sorted(links)[:16]


def _observed_wandb(detail: dict) -> list[str]:
    values = [detail.get("wandb_url"), detail.get("wandb_run_url")]
    if isinstance(detail.get("wandb_urls"), list):
        values.extend(detail["wandb_urls"][:16])
    wandb = detail.get("wandb")
    if isinstance(wandb, dict) and wandb.get("enabled") is not False:
        values.append(wandb.get("url"))
        parts = [wandb.get(key) for key in ("entity", "project", "run_id")]
        if all(isinstance(part, str) and _SEGMENT.fullmatch(part) for part in parts):
            values.append(f"https://wandb.ai/{parts[0]}/{parts[1]}/runs/{parts[2]}")
    return _wandb_urls(values)


def _timestamp(value, *, now):
    return value if (type(value) in (int, float) and math.isfinite(value)
                     and 0 < value <= now) else None


def _source(source, observed_at, reason, *, now, status=None):
    observed_at = _timestamp(observed_at, now=now)
    return {"source": source, "observed_at": observed_at,
            "age_seconds": round(now - observed_at, 1) if observed_at is not None else None,
            "freshness": (status or freshness(observed_at, now=now)) if observed_at is not None else "unknown",
            "max_age_seconds": 300 if source == "Dispatcher" else 120, "reason": reason}


def _read_exact(root: Path, parts: tuple[str, ...], *, limit=MAX_LOG_BYTES, tail=True):
    """Use descriptor-relative opens to reject parent and final symlink races."""
    if not parts or any(not _SEGMENT.fullmatch(part) for part in parts):
        raise ValueError("Invalid controller log identity")
    descriptors = []
    try:
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        descriptors.append(directory)
        for part in parts[:-1]:
            directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            descriptors.append(directory)
        descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        descriptors.append(descriptor)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Log is not a regular controller-local file")
        if not tail and info.st_size > limit:
            raise ValueError("Receipt is too large")
        start = max(0, info.st_size - limit) if tail else 0
        os.lseek(descriptor, start, os.SEEK_SET)
        data = os.read(descriptor, limit)
        if start and b"\n" in data:
            data = data.split(b"\n", 1)[1]
        return data.decode("utf-8", errors="replace"), info.st_mtime, bool(start)
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _local_log(database, parts, label, *, worker=None, now, run_id=None):
    result = {"id": "/".join(parts), "label": label, "source": "controller-local log",
              "worker": worker, "run_id": run_id, "available": False, "text": "",
              "observed_at": None, "truncated": False, "reason": "No captured log is available yet"}
    try:
        raw, modified, truncated = _read_exact(database.root, parts)
        result.update(available=True, text=sanitize_log(raw),
                      observed_at=_timestamp(modified, now=now),
                      truncated=truncated or len(raw.splitlines()) > MAX_LOG_LINES,
                      reason="File modification time describes log capture, not TPU activity")
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        result["reason"] = "Log cannot be read safely from the controller-local state directory"
    return result


def capture_worker_inspection(workers) -> list[dict]:
    """Producer-side allowlist: persist diagnostics without tokens or command lines."""
    if not isinstance(workers, list):
        return []
    result = []
    for worker in workers[:MAX_WORKERS]:
        if not isinstance(worker, dict):
            continue
        row = {key: worker[key] for key in (
            "index", "worker_index", "observed_at", "boot_id", "instance_name", "zone",
            "accelerator", "device_idle", "idle", "assigned_work_active", "device_pids",
            "unit_active", "phase", "state", "optimizer_progress",
        ) if key in worker}
        if isinstance(row.get("optimizer_progress"), dict):
            row["optimizer_progress"] = {key: value for key, value in row["optimizer_progress"].items()
                if key in {"completed", "total", "process_index"} and type(value) is int}
        row["wandb_urls"] = _observed_wandb(worker)
        row["processes"] = _processes({"processes": worker.get("processes", [])})
        if isinstance(worker.get("log_tail"), str):
            row["log_tail"] = sanitize_log(worker["log_tail"][-MAX_LOG_BYTES:])
        result.append(row)
    return result


def _processes(detail):
    result = []
    candidates = list(detail.get("processes") or []) if isinstance(detail.get("processes"), list) else []
    for worker in (detail.get("workers") or [])[:MAX_WORKERS] if isinstance(detail.get("workers"), list) else []:
        if not isinstance(worker, dict) or not isinstance(worker.get("processes"), list):
            continue
        candidates.extend({**process, "worker_index": worker.get("worker_index", worker.get("index"))}
                          for process in worker["processes"][:64] if isinstance(process, dict))
    for process in candidates[:128]:
        if not isinstance(process, dict) or type(process.get("pid")) is not int or process["pid"] <= 0:
            continue
        kind = process.get("kind")
        row = {"pid": process["pid"],
               "worker_index": process.get("worker_index") if type(process.get("worker_index")) is int else None,
               "kind": kind if isinstance(kind, str) and kind in {"trainer", "evaluator", "inference", "bootstrap", "workload"} else "workload"}
        if row not in result:
            result.append(row)
    return result


def _external_logs(database, run, detail, *, workers, now):
    run_id = run["run_id"]
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        return []
    result = []
    # Adapter contracts. No observation can supply or override a filesystem path.
    layouts = {
        "shared-shard-worker": "shared-inference-controller",
        "rlvr-training": "rlvr-controller",
    }
    kind = detail.get("run_kind")
    adapter = layouts.get(kind) if isinstance(kind, str) else None
    for layout in ([adapter] if adapter else list(layouts.values())):
        base = (layout, "runs", run_id)
        result.append(_local_log(database, base + ("stage.log",), "Workload preparation", now=now, run_id=run_id))
        if layout == "shared-inference-controller":
            result.extend(_local_log(database, base + (str(index), "worker.log"),
                                     f"Worker {index}", worker=index, now=now, run_id=run_id)
                          for index in range(workers))
        else:
            result.append(_local_log(database, base + ("controller.log",), "Training controller", now=now, run_id=run_id))
    if adapter is None:
        result = [log for log in result if log["available"]]
    observed_at = _timestamp(detail.get("observation_time", run.get("observed_at")), now=now)
    sources = [(None, detail)]
    if isinstance(detail.get("workers"), list):
        sources.extend((worker.get("worker_index", worker.get("index")), worker)
                       for worker in detail["workers"][:MAX_WORKERS] if isinstance(worker, dict))
    for worker_index, source in sources:
        worker_index = worker_index if type(worker_index) is int and 0 <= worker_index < MAX_WORKERS else None
        for key in ("log_tail", "stdout_tail", "stderr_tail"):
            raw = source.get(key)
            if not isinstance(raw, str) or not raw:
                continue
            result.append({"id": f"{run_id}/{worker_index}/{key}", "run_id": run_id,
                           "label": f"Worker {worker_index} log" if worker_index is not None else "Workload log",
                           "source": "captured worker observation", "worker": worker_index,
                           "available": True, "text": sanitize_log(raw[-MAX_LOG_BYTES:]),
                           "observed_at": _timestamp(source.get("log_observed_at", source.get("observed_at")), now=now) or observed_at,
                           "truncated": True, "reason": "Bounded log captured by the workload observer"})
    return result[:MAX_WORKERS + 3]


def inspect_resource(database: Database, snapshot: dict, resource_id: str, *, now=None) -> dict | None:
    now = time.time() if now is None else now
    resource = next((row for row in snapshot["resources"] if row["resource_id"] == resource_id), None)
    if resource is None:
        return None
    result = {"resource": resource, "generated_at": now, "runs": [], "logs": [], "wandb_urls": [],
              "freshness": [], "limitations": [
                  "Refresh inspection reads controller records. Verify TPU now performs an explicit read-only worker check.",
                  "Log timestamps and W&B links do not prove current device activity."]}
    result["freshness"].append(_source("Cloud inventory", resource.get("cloud_observed_at"),
        resource.get("cloud_error") or "Exact TPU API observation", now=now, status=resource.get("cloud_freshness")))
    worker_evidence = resource.get("worker_observation") or {}
    result["freshness"].append(_source("Worker devices", worker_evidence.get("observed_at"),
        worker_evidence.get("reason") or "No all-worker device observation captured", now=now,
        status=worker_evidence.get("freshness")))
    result["freshness"].append(_source("Dispatcher", resource.get("autostart_observed_at"),
        resource.get("autostart_reason") or "No dispatcher observation", now=now,
        status=resource.get("autostart_freshness")))
    try:
        expected_workers = infer_num_workers(resource.get("accelerator") or "")
    except ValueError:
        expected_workers = 1
    workers = min(expected_workers, MAX_WORKERS)
    if expected_workers > MAX_WORKERS:
        result["limitations"].append(f"Log inspection is limited to the first {MAX_WORKERS} workers")
    matched = []
    for experiment in snapshot["experiments"]:
        details = {detail["run_id"]: detail for detail in experiment.get("shard_details", []) if detail.get("run_id")}
        for run in experiment.get("external_runs", []):
            if (run["resource_id"] == resource_id and run["tpu_name"] == resource["tpu_name"]
                    and run["zone"] == resource.get("zone")):
                matched.append((experiment, run, details.get(run["run_id"], {})))
    matched.sort(key=lambda item: item[1].get("created_at", 0), reverse=True)
    for experiment, run, progress_detail in matched[:MAX_RUNS]:
        detail = _detail_json(run.get("detail"))
        if detail.get("run_id", run["run_id"]) != run["run_id"]:
            continue
        logs = _external_logs(database, run, detail, workers=workers, now=now)
        if run["state"] in {"LOST", "SUCCEEDED"}:
            for log in logs:
                log["historical"] = True
                log["label"] += " · previous run " + run["run_id"][:8]
        links = _observed_wandb(detail)
        if re.fullmatch(r"[0-9a-f]{32}", run["run_id"]):
            try:
                raw, _, _ = _read_exact(database.root,
                    ("sft-recovery", "runs", run["run_id"], "launch-receipt.json"), limit=65536, tail=False)
                receipt = json.loads(raw)
                if (isinstance(receipt, dict) and receipt.get("accepted") is True
                        and receipt.get("claim_token") == run.get("claim_token")
                        and isinstance(receipt.get("wandb"), dict)):
                    links.extend(_observed_wandb({"wandb": {**receipt["wandb"], "run_id": run["run_id"]}}))
            except (OSError, ValueError, TypeError):
                pass
        for worker in detail.get("workers", [])[:MAX_WORKERS] if isinstance(detail.get("workers"), list) else []:
            if isinstance(worker, dict):
                links.extend(_observed_wandb(worker))
        links = sorted(set(links + _wandb_urls(log["text"] for log in logs)))
        result["runs"].append({"run_id": run["run_id"], "kind": experiment.get("task_kind"),
            "experiment_id": experiment["experiment_id"], "shard_id": run["shard_id"], "state": run["state"],
            "phase": progress_detail.get("phase") or detail.get("phase"),
            "activity": progress_detail.get("activity"), "progress": progress_detail.get("progress"),
            "observed_at": progress_detail.get("observed_at", run.get("observed_at")),
            "historical": run["state"] in {"LOST", "SUCCEEDED"},
            "processes": _processes(detail), "wandb_urls": links})
        result["logs"].extend(logs)
        result["wandb_urls"].extend(links)
    job_id = resource.get("job_id")
    if job_id and isinstance(job_id, str) and _SEGMENT.fullmatch(job_id):
        with database.connect() as connection:
            attempt = connection.execute("SELECT * FROM attempts WHERE job_id=? AND resource_id=? ORDER BY number DESC LIMIT 1",
                                         (job_id, resource_id)).fetchone()
        if attempt:
            base = ("jobs", job_id, "attempts", f"{attempt['number']:04d}")
            logs = [_local_log(database, base + (f"worker-{index}.log",), f"Job worker {index}",
                               worker=index, now=now, run_id=job_id) for index in range(workers)]
            if attempt["controller_status"]:
                logs.append(_local_log(database, base + ("controller.log",), "Job controller", now=now, run_id=job_id))
            result["logs"].extend(logs)
            result["wandb_urls"].extend(_wandb_urls(log["text"] for log in logs))
            experiment = next((row for row in snapshot["experiments"]
                if any(job.get("job_id") == job_id and job.get("role") == "WORKLOAD" for job in row.get("jobs", []))), None)
            with database.connect() as connection:
                heartbeat = connection.execute(
                    "SELECT * FROM workload_heartbeats WHERE job_id=? AND observed_at>=? ORDER BY id DESC LIMIT 1",
                    (job_id, attempt["started_at"])).fetchone()
            reservation = resource.get("reservation") or {}
            capacity_holder = reservation.get("kind") == "CAPACITY_HOLD" and reservation.get("confirmed") is True
            if not capacity_holder and experiment is None:
                from jobman.board_capacity import capacity_script_sha256
                capacity_holder = bool(capacity_script_sha256(database, resource))
            native_activity = _activity("WAITING" if capacity_holder else "UNVERIFIED",
                "This job holds capacity; its running status is not workload activity." if capacity_holder else
                "Native attempt status does not independently prove workload device activity.",
                heartbeat["observed_at"] if heartbeat and not capacity_holder else None)
            if capacity_holder:
                native_activity["label"] = "Capacity reservation"
            progress = None
            if heartbeat and not capacity_holder:
                unit = "optimizer_steps" if ((experiment and experiment.get("task_kind") == "training")
                    or heartbeat["phase"] in {"training", "train", "optimizer", "production"}) else "predictions"
                progress = {**_progress(heartbeat["completed_units"], heartbeat["total_units"], unit),
                            "observed_at": heartbeat["observed_at"],
                            "freshness": freshness(heartbeat["observed_at"], now=now)}
            result["runs"].append({"run_id": job_id, "kind": "capacity_hold" if capacity_holder else (experiment.get("task_kind") if experiment else "jobman"),
                "experiment_id": experiment["experiment_id"] if experiment else None,
                "shard_id": None, "state": attempt["status"], "phase": heartbeat["phase"] if heartbeat else None,
                "activity": native_activity, "progress": progress,
                "observed_at": heartbeat["observed_at"] if heartbeat else attempt["controller_updated_at"],
                "attempt": attempt["number"],
                "historical": attempt["status"] != "RUNNING", "processes": [],
                "wandb_urls": _wandb_urls(log["text"] for log in logs)})
            result["limitations"].append("Native job logs identify the attempt; old attempts do not record the TPU boot identity")
    for run in result["runs"]:
        result["freshness"].append(_source("Workload " + run["run_id"][:12], run.get("observed_at"),
            (run.get("activity") or {}).get("reason") or "Latest matching workload observation", now=now))
    result["wandb_urls"] = sorted(set(result["wandb_urls"]))[:32]
    if not any(log["available"] for log in result["logs"]):
        result["limitations"].append("No log tail has been captured for this TPU's matching workload yet")
    return result
