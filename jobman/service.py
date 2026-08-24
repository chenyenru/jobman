from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import yaml

from jobman.config import LoadedQueue, infer_num_workers, load_queue, load_submission
from jobman.database import Database
from jobman.naming import with_user_prefix


def queue_digest(queue: LoadedQueue) -> str:
    digest = hashlib.sha256()
    digest.update(queue.path.read_bytes())
    for path in queue.bootstrap_scripts:
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    for path in queue.remote_sources:
        digest.update(str(path).encode())
        stat = path.stat()
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def session_name(queue_name: str) -> str:
    safe = "".join(character if character.isalnum() or character in "-_" else "-" for character in queue_name)
    return f"jobman-queue-{safe}"[:80]


def _snapshot_queue(database: Database, queue: LoadedQueue, digest: str) -> Path:
    root = database.root / "queues" / queue.config.name / "snapshots" / digest
    config_path = root / "queue.yaml"
    if config_path.exists():
        return config_path
    bootstrap_dir = root / "bootstrap"
    bootstrap_dir.mkdir(parents=True, exist_ok=True)
    data = queue.config.model_dump(mode="json")
    for index, (step, source) in enumerate(zip(data["bootstrap"], queue.bootstrap_scripts)):
        target = bootstrap_dir / f"{index:03d}.sh"
        shutil.copy2(source, target)
        os.chmod(target, 0o400)
        step["script"] = f"bootstrap/{target.name}"
    for item, source in zip(data["remote"]["files"], queue.remote_sources):
        item["source"] = str(source)
    if data["remote"].get("ssh_key"):
        data["remote"]["ssh_key"] = str(Path(data["remote"]["ssh_key"]).expanduser().resolve())
    config_path.write_text(yaml.safe_dump(data, sort_keys=False))
    os.chmod(config_path, 0o400)
    return config_path


def register_queue(database: Database, queue: LoadedQueue) -> Path:
    digest = queue_digest(queue)
    existing = database.queue(queue.config.name)
    if existing and existing["config_hash"] != digest:
        non_absent = [
            row["tpu_name"] for row in database.resources(queue.config.name) if row["status"] != "ABSENT"
        ]
        if non_absent:
            raise ValueError(
                f"queue {queue.config.name!r} has allocated resources; stop it before changing configuration"
            )
    snapshot_path = _snapshot_queue(database, queue, digest)
    database.register_queue(
        name=queue.config.name,
        config_path=str(snapshot_path),
        config_json=queue.config.model_dump_json(),
        config_hash=digest,
    )
    database.ensure_resources(
        queue.config.name, queue.config.capacity, user=queue.config.remote.user
    )
    database.prune_resources(queue.config.name, queue.config.capacity)
    return snapshot_path


def queue_is_running(queue_name: str) -> bool:
    if shutil.which("tmux") is None:
        return False
    return subprocess.run(
        ["tmux", "has-session", "-t", session_name(queue_name)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def start_queue(queue_path: str | Path, *, database: Database | None = None, foreground: bool = False) -> LoadedQueue:
    database = database or Database()
    queue = load_queue(queue_path)
    snapshot_path = register_queue(database, queue)
    if foreground:
        from jobman.supervisor import QueueSupervisor

        raise SystemExit(QueueSupervisor(queue, database).run())
    missing = [name for name in ("gcloud", "tmux") if shutil.which(name) is None]
    if missing:
        raise RuntimeError(f"missing required command(s): {', '.join(missing)}")
    if queue_is_running(queue.config.name):
        return queue
    from jobman.cloud import CloudRuntime

    try:
        CloudRuntime(load_queue(snapshot_path)).validate_bucket_region()
    except Exception as exc:
        database.mark_queue(queue.config.name, "ERROR", error=str(exc))
        raise
    command = [sys.executable, "-m", "jobman.cli", "_supervise", str(snapshot_path)]
    result = subprocess.run(
        ["tmux", "new-session", "-d", "-s", session_name(queue.config.name), *command],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        raise RuntimeError(f"could not start queue supervisor: {result.stderr.strip()}")
    return queue


def stop_queue(queue_name: str, *, database: Database | None = None) -> None:
    database = database or Database()
    row = database.queue(queue_name)
    if row is None:
        raise ValueError(f"queue not found: {queue_name}")
    database.mark_queue(queue_name, "STOPPING", pid=row["supervisor_pid"])
    if not queue_is_running(queue_name):
        from jobman.cloud import CloudRuntime

        queue = load_queue(row["config_path"])
        runtime = CloudRuntime(queue)
        try:
            database.recover_active_jobs(queue_name)
            for resource in database.resources(queue_name):
                if resource["status"] != "ABSENT":
                    runtime.delete(resource["tpu_name"])
                    database.update_resource(resource["id"], "ABSENT")
        except Exception as exc:
            database.mark_queue(queue_name, "ERROR", error=f"stop cleanup failed: {exc}")
            raise
        database.mark_queue(queue_name, "STOPPED")


def submit(
    input_path: str | Path,
    queue_path: str | Path,
    *,
    database: Database | None = None,
    autostart: bool = True,
) -> list[str]:
    database = database or Database()
    queue = load_queue(queue_path)
    register_queue(database, queue)
    if autostart:
        start_queue(queue.path, database=database)
    num_workers = infer_num_workers(queue.config.tpu.accelerator)
    entries = load_submission(input_path, num_workers=num_workers)

    prepared: list[dict] = []
    for entry in entries:
        job_id = with_user_prefix(queue.config.remote.user, f"j-{uuid.uuid4().hex[:12]}")
        snapshot_dir = database.jobs_root / job_id / "input"
        snapshot_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(entry.task.path, snapshot_dir / "task.yaml")
        shutil.copy2(entry.task.script, snapshot_dir / "run.sh")
        if entry.task.controller_script is not None:
            shutil.copy2(entry.task.controller_script, snapshot_dir / "controller.sh")
        os.chmod(snapshot_dir / "task.yaml", 0o400)
        os.chmod(snapshot_dir / "run.sh", 0o500)
        if entry.task.controller_script is not None:
            os.chmod(snapshot_dir / "controller.sh", 0o500)
        task_json = json.dumps(entry.task.config.model_dump(mode="json"), sort_keys=True)
        (snapshot_dir / "task.json").write_text(task_json + "\n")
        os.chmod(snapshot_dir / "task.json", 0o400)
        prepared.append(
            {
                "job_id": job_id,
                "submission_id": entry.submission_id,
                "task_name": with_user_prefix(
                    queue.config.remote.user, entry.task.config.name
                ),
                "task_json": task_json,
                "snapshot_dir": str(snapshot_dir),
                "needs": list(entry.needs),
            }
        )
    job_ids = database.create_submission(
        queue.config.name, prepared, user=queue.config.remote.user
    )
    return job_ids


def latest_log_paths(database: Database, job_id: str, attempt_number: int | None = None) -> list[Path]:
    attempts = database.attempts(job_id)
    if attempt_number is not None:
        attempts = [attempt for attempt in attempts if attempt["number"] == attempt_number]
    elif attempts:
        attempts = [attempts[-1]]
    paths: list[Path] = []
    for attempt in attempts:
        root = Path(attempt["log_dir"])
        if root.exists():
            paths.extend(sorted(root.glob("*.log")))
    return paths
