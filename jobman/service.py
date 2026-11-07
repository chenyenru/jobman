from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from collections.abc import Sequence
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
        queue.config.name,
        queue.config.capacity,
        user=queue.config.remote.user,
        resource_index_start=queue.config.resource_index_start,
        resource_name_prefix=queue.config.resource_name_prefix,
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


def start_queue(
    queue_path: str | Path,
    *,
    database: Database | None = None,
    foreground: bool = False,
    adopt_existing: bool = False,
    reset_existing: bool = False,
) -> LoadedQueue:
    database = database or Database()
    queue = load_queue(queue_path)
    if not adopt_existing and not reset_existing and not queue_is_running(queue.config.name):
        # A normal start deletes every slot that isn't ABSENT (READY holds and handed-off replacements included).
        live = [row["tpu_name"] for row in database.resources(queue.config.name) if row["status"] != "ABSENT"]
        if live:
            raise ValueError(
                f"queue {queue.config.name!r} has {len(live)} existing TPU slot(s) ({', '.join(live[:5])}"
                f"{', ...' if len(live) > 5 else ''}); a normal start would delete them. Use --adopt-existing to keep "
                "and monitor them, or --reset-existing to delete them and start fresh"
            )
    if adopt_existing:
        existing = database.queue(queue.config.name)
        if existing is None:
            raise ValueError(
                f"queue {queue.config.name!r} is not registered; "
                "adopt-existing requires its immutable registered snapshot"
            )
        snapshot_path = Path(existing["config_path"])
        if Path(queue_path).expanduser().resolve() != snapshot_path.expanduser().resolve():
            raise ValueError(
                "adopt-existing requires the queue's immutable registered snapshot: "
                f"{snapshot_path}"
            )
    else:
        snapshot_path = register_queue(database, queue)
    if foreground:
        from jobman.supervisor import QueueSupervisor

        raise SystemExit(
            QueueSupervisor(queue, database, adopt_existing=adopt_existing).run()
        )
    missing = [name for name in ("gcloud", "tmux") if shutil.which(name) is None]
    if missing:
        raise RuntimeError(f"missing required command(s): {', '.join(missing)}")
    if queue_is_running(queue.config.name):
        return queue
    # The bucket-region check runs on each TPU during preparation, so starting
    # a queue makes no Cloud Storage call from the controller.
    command =[sys.executable, "-m", "jobman.cli", "_supervise", str(snapshot_path)]
    if adopt_existing:
        command.append("--adopt-existing")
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
                database.release_capacity_request(resource["id"])
                if resource["status"] != "ABSENT":
                    runtime.delete(resource["tpu_name"])
                    database.update_resource(resource["id"], "ABSENT")
        except Exception as exc:
            database.mark_queue(queue_name, "ERROR", error=f"stop cleanup failed: {exc}")
            raise
        database.mark_queue(queue_name, "STOPPED")


def recover_missing_slot(
    queue_name: str,
    slot: int,
    *,
    database: Database | None = None,
) -> tuple[str, list[str]]:
    """Recover one stale slot only after fresh cloud absence is proven."""
    database = database or Database()
    row = database.queue(queue_name)
    if row is None:
        raise ValueError(f"queue not found: {queue_name}")
    if queue_is_running(queue_name):
        raise ValueError(f"queue {queue_name!r} is still running")
    resources = [item for item in database.resources(queue_name) if item["slot"] == slot]
    if not resources:
        raise ValueError(f"slot not found: {queue_name}:{slot}")
    resource = resources[0]
    from jobman.cloud import CloudRuntime

    runtime = CloudRuntime(load_queue(row["config_path"]))
    vm_state, queued_resource_state = runtime.resource_states(resource["tpu_name"])
    if (vm_state, queued_resource_state) != ("NOT_FOUND", "NOT_FOUND"):
        raise ValueError(
            f"refusing to recover {resource['id']}: fresh cloud state is "
            f"VM={vm_state}, queued-resource={queued_resource_state}; expected NOT_FOUND/NOT_FOUND"
        )
    detail = (
        "slot recovered after fresh cloud verification: "
        "TPU VM and queued resource are NOT_FOUND"
    )
    recovered = database.recover_active_resource(resource["id"], detail)
    return resource["tpu_name"], [job["id"] for job in recovered]


def relaunch_terminal_slot(
    queue_name: str, slot: int, new_name: str, *, database: Database | None = None,
) -> tuple[str, str, list[str]]:
    """Replace one freshly terminal slot and request capacity under a clean name."""
    database = database or Database()
    if queue_is_running(queue_name):
        raise ValueError(f"queue {queue_name!r} supervisor must be stopped first")
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,62}", new_name):
        raise ValueError(f"invalid TPU resource name: {new_name!r}")
    row = database.queue(queue_name)
    if row is None:
        raise ValueError(f"queue not found: {queue_name}")
    matches = [item for item in database.resources(queue_name) if item["slot"] == slot]
    if not matches:
        raise ValueError(f"slot not found: {queue_name}:{slot}")
    resource = matches[0]
    with database.connect() as connection:
        owner = connection.execute(
            """SELECT run_id FROM external_runs WHERE resource_id=?
               AND state IN ('LAUNCHING','RUNNING','UNKNOWN') LIMIT 1""",
            (resource["id"],),
        ).fetchone()
    if owner is not None:
        raise ValueError(
            f"refusing to replace {resource['id']}: active external run {owner['run_id']}"
        )
    from jobman.cloud import CloudRuntime
    runtime = CloudRuntime(load_queue(row["config_path"]))
    vm, queued = runtime.resource_states(resource["tpu_name"])
    terminal_vm = {"NOT_FOUND", "PREEMPTED", "TERMINATED", "STOPPED", "SUSPENDED"}
    if vm not in terminal_vm or queued not in {"FAILED", "SUSPENDED"}:
        raise ValueError(
            f"refusing to replace {resource['id']}: fresh cloud state is "
            f"VM={vm}, queued-resource={queued}"
        )
    target_vm, target_queued = runtime.resource_states(new_name)
    if (target_vm, target_queued) != ("NOT_FOUND", "NOT_FOUND"):
        raise ValueError(
            f"replacement name {new_name} is already present: "
            f"VM={target_vm}, queued-resource={target_queued}"
        )
    runtime.delete(resource["tpu_name"])
    detail = (
        f"terminal TPU replaced after fresh cloud verification: VM={vm}, "
        f"queued-resource={queued}; replacement={new_name}"
    )
    recovered = database.recover_active_resource(resource["id"], detail)
    database.replace_absent_resource_identity(resource["id"], new_name)
    database.update_resource(resource["id"], "PROVISIONING")
    try:
        runtime.request_capacity(new_name)
    except Exception as exc:
        database.update_resource(resource["id"], "ERROR", error=str(exc))
        raise
    return resource["tpu_name"], new_name, [job["id"] for job in recovered]


def _load_compatible_queues(
    queue_paths: str | Path | Sequence[str | Path],
    *, hf_portable: bool = False,
) -> list[LoadedQueue]:
    if isinstance(queue_paths, (str, Path)):
        paths = [queue_paths]
    else:
        paths = list(queue_paths)
    if not paths:
        raise ValueError("at least one queue is required")

    queues = [load_queue(path) for path in paths]
    names = [queue.config.name for queue in queues]
    if len(names) != len(set(names)):
        raise ValueError("each eligible queue must have a unique name")

    primary = queues[0].config
    primary_region = primary.tpu.zone.rsplit("-", 1)[0]
    incompatibilities: list[str] = []
    for queue in queues[1:]:
        candidate = queue.config
        differences = []
        if candidate.remote.user != primary.remote.user:
            differences.append("remote.user")
        if candidate.tpu.accelerator != primary.tpu.accelerator:
            differences.append("tpu.accelerator")
        if candidate.tpu.runtime_version != primary.tpu.runtime_version:
            differences.append("tpu.runtime_version")
        if not hf_portable and candidate.tpu.zone.rsplit("-", 1)[0] != primary_region:
            differences.append("TPU region")
        if not hf_portable and candidate.storage.bucket != primary.storage.bucket:
            differences.append("storage.bucket")
        if candidate.storage.mount != primary.storage.mount:
            differences.append("storage.mount")
        if candidate.environment != primary.environment:
            differences.append("environment")
        if differences:
            incompatibilities.append(
                f"{candidate.name} differs in {', '.join(differences)}"
            )
    if incompatibilities:
        raise ValueError(
            "eligible queues must share the same workload contract: "
            + "; ".join(incompatibilities)
        )
    return queues


def submit(
    input_path: str | Path,
    queue_path: str | Path | Sequence[str | Path],
    *,
    database: Database | None = None,
    autostart: bool = True,
) -> list[str]:
    database = database or Database()
    paths = [queue_path] if isinstance(queue_path, (str, Path)) else list(queue_path)
    if not paths:
        raise ValueError("at least one queue is required")
    initial_queues = [load_queue(path) for path in paths]
    num_workers = min(infer_num_workers(queue.config.tpu.accelerator) for queue in initial_queues)
    entries = load_submission(input_path, num_workers=num_workers)
    queues = _load_compatible_queues(paths, hf_portable=all(entry.task.config.hf_checkpoint for entry in entries))
    for queue in queues:
        register_queue(database, queue)
    primary = queues[0]

    if autostart:
        for queue in queues:
            start_queue(queue.path, database=database)

    prepared: list[dict] = []
    for entry in entries:
        job_id = with_user_prefix(primary.config.remote.user, f"j-{uuid.uuid4().hex[:12]}")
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
        if entry.task.config.hf_checkpoint:
            shutil.copy2(Path(__file__).with_name("hf_transfer.py"), snapshot_dir / "hf_transfer.py")
            (snapshot_dir / "hf_checkpoint.json").write_text(entry.task.config.hf_checkpoint.model_dump_json())
            os.chmod(snapshot_dir / "hf_transfer.py", 0o400)
            os.chmod(snapshot_dir / "hf_checkpoint.json", 0o400)
        task_json = json.dumps(entry.task.config.model_dump(mode="json"), sort_keys=True)
        (snapshot_dir / "task.json").write_text(task_json + "\n")
        os.chmod(snapshot_dir / "task.json", 0o400)
        prepared.append(
            {
                "job_id": job_id,
                "submission_id": entry.submission_id,
                "task_name": with_user_prefix(
                    primary.config.remote.user, entry.task.config.name
                ),
                "task_json": task_json,
                "snapshot_dir": str(snapshot_dir),
                "needs": list(entry.needs),
            }
        )
    job_ids = database.create_submission(
        primary.config.name,
        prepared,
        user=primary.config.remote.user,
        eligible_queue_names=[queue.config.name for queue in queues],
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
