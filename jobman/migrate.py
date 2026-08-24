from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

from jobman.config import infer_num_workers, parse_duration
from jobman.database import Database
from jobman.service import submit


class MigrationError(ValueError):
    pass


def _read_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise MigrationError(f"legacy file must contain a mapping: {path}")
    return value


def _safe_name(value: str) -> str:
    value = re.sub(r"\$\{tpu\.accelerator\}", "queue", value)
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return value or "migrated-queue"


def _workers(value):
    if value == "all":
        return "all"
    if isinstance(value, int):
        return [value]
    return list(value)


def _legacy_state(tasks_path: Path) -> tuple[Path, dict]:
    path = tasks_path.with_name(tasks_path.stem + "_state.yaml")
    return path, _read_yaml(path) if path.exists() else {}


def _terminal_state(task_id: str, state: dict) -> str | None:
    task_state = state.get("tasks", {}).get(task_id, {})
    running = task_state.get("running", []) or []
    if running:
        if any(entry.get("external") for entry in running if isinstance(entry, dict)):
            raise MigrationError(f"task {task_id!r} has an external running claim")
        raise MigrationError(f"task {task_id!r} still has a running claim; cleanly stop legacy workers first")
    if not task_state.get("done", False):
        return None
    history = task_state.get("history", []) or []
    if not history:
        raise MigrationError(f"task {task_id!r} is done but has no outcome history")
    outcome = history[-1].get("status")
    if outcome == "completed":
        return "SUCCEEDED"
    if outcome == "failed":
        return "FAILED"
    raise MigrationError(f"task {task_id!r} has ambiguous terminal outcome {outcome!r}")


def migrate_legacy(
    legacy_worker: str | Path,
    legacy_tasks: str | Path,
    output: str | Path,
    retry_for: str,
    *,
    database: Database | None = None,
) -> dict:
    parse_duration(retry_for)
    worker_path = Path(legacy_worker).expanduser().resolve()
    tasks_path = Path(legacy_tasks).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    if output_path.exists() and any(output_path.iterdir()):
        raise MigrationError(f"output directory is not empty: {output_path}")

    worker = _read_yaml(worker_path)
    task_file = _read_yaml(tasks_path)
    state_path, state = _legacy_state(tasks_path)
    try:
        tpu = worker["tpu"]
        accelerator = tpu["accelerator"]
        task_group = task_file["accelerators"][accelerator]
        legacy_task_list = task_group.get("tasks", [])
        gcsfuse = worker["gcsfuse"]
        remote_user = worker["job"]["remote_user"]
    except (KeyError, TypeError) as exc:
        raise MigrationError(f"unsupported or incomplete legacy configuration: missing {exc}") from exc

    if tpu.get("allocation_mode") != "queued-resources":
        raise MigrationError("only legacy queued-resources TPU configurations can be migrated")
    if gcsfuse.get("extra_mounts"):
        raise MigrationError("legacy extra_mounts are unsupported in v4")
    if gcsfuse.get("cache"):
        raise MigrationError("legacy gcsfuse cache settings are unsupported in v4")
    if tpu.get("startup_script"):
        raise MigrationError("legacy TPU startup scripts are unsupported in v4")
    if tpu.get("flags"):
        raise MigrationError("legacy free-form TPU flags are unsupported in v4")
    if worker.get("job", {}).get("env_type"):
        raise MigrationError("legacy environment-manager configuration must move into bootstrap scripts")

    defaults = task_file.get("defaults", {}) or {}
    repos = task_file.get("repos", {}) or {}
    unsupported: list[str] = []
    seen: set[str] = set()
    terminal_states: dict[str, str | None] = {}
    for task in legacy_task_list:
        task_id = task.get("id")
        if not task_id or task_id in seen:
            raise MigrationError(f"legacy task id is missing or duplicated: {task_id!r}")
        seen.add(task_id)
        max_jobs = task.get("max_jobs", task_group.get("max_jobs", defaults.get("max_jobs", 1)))
        if max_jobs != 1:
            unsupported.append(f"{task_id}: max_jobs={max_jobs}")
        if task.get("hide", False):
            unsupported.append(f"{task_id}: hide=true")
        env_name = task.get("env", task_group.get("env", defaults.get("env")))
        if env_name:
            unsupported.append(f"{task_id}: env={env_name}")
        task_zone = task.get("zone", task_group.get("zone", defaults.get("zone", tpu["zone"])))
        if task_zone != tpu["zone"]:
            unsupported.append(f"{task_id}: zone={task_zone}")
        terminal_states[task_id] = _terminal_state(task_id, state)
    if unsupported:
        raise MigrationError("unsupported legacy semantics:\n  " + "\n  ".join(unsupported))

    output_path.mkdir(parents=True, exist_ok=True)
    setup_dir = output_path / "setup"
    tasks_dir = output_path / "tasks"
    setup_dir.mkdir()
    tasks_dir.mkdir()

    bootstrap = []
    prefixes = worker.get("job", {}).get("queue", {}).get("prefix", []) or []
    if isinstance(prefixes, str):
        prefixes = [{"name": "prefix", "workers": [0], "run": prefixes, "required": True}]
    for index, prefix in enumerate(prefixes):
        if not prefix.get("required", False):
            raise MigrationError(f"legacy non-required prefix {prefix.get('name', index)!r} is unsupported")
        script_name = f"bootstrap-{index + 1:02d}-{_safe_name(prefix.get('name', 'step'))}.sh"
        content = prefix.get("run", "")
        (setup_dir / script_name).write_text(content if content.endswith("\n") else content + "\n")
        bootstrap.append({"script": f"setup/{script_name}", "workers": _workers(prefix.get("workers", "all"))})

    remote_files = []
    ssh = worker.get("ssh", {}) or {}
    identities = ssh.get("identities", []) or []
    staged = set()
    config_entries: list[str] = []
    for identity in identities:
        for key, mode in (("private_key", "0600"), ("public_key", "0644")):
            source = identity.get(key)
            if source and source not in staged:
                staged.add(source)
                remote_files.append({"source": source, "destination": source, "mode": mode})
        if identity.get("config_entry"):
            config_entries.append(identity["config_entry"].rstrip())
    if config_entries:
        ssh_script = "set -euo pipefail\nmkdir -p ~/.ssh\nchmod 0700 ~/.ssh\ncat >> ~/.ssh/config <<'EOF'\n"
        ssh_script += "\n".join(config_entries) + "\nEOF\nchmod 0600 ~/.ssh/config\n"
        (setup_dir / "ssh-config.sh").write_text(ssh_script)
        bootstrap.insert(0, {"script": "setup/ssh-config.sh", "workers": "all"})

    environment = dict(worker.get("job", {}).get("environment", {}) or {})
    environment.pop("TPU_NAME", None)
    environment.pop("ZONE", None)
    environment["NUM_HOSTS"] = infer_num_workers(accelerator)

    queue_name = _safe_name(worker.get("job", {}).get("name", tpu.get("name", "migrated-queue")))
    queue_config = {
        "version": 4,
        "name": queue_name,
        "capacity": 1,
        "idle_timeout": "10m",
        "tpu": {
            "zone": tpu["zone"],
            "accelerator": accelerator,
            "runtime_version": tpu["version"],
            "spot": tpu.get("pricing") == "spot",
        },
        "storage": {"bucket": gcsfuse["bucket_name"], "mount": gcsfuse["mount_path"]},
        "remote": {
            "user": remote_user,
            "ssh_key": ssh.get("private_key"),
            "files": remote_files,
        },
        "environment": environment,
        "bootstrap": bootstrap,
    }
    queue_path = output_path / "queue.yaml"
    queue_path.write_text(yaml.safe_dump(queue_config, sort_keys=False))

    manifest_entries = []
    for task in legacy_task_list:
        task_id = task["id"]
        task_dir = tasks_dir / task_id
        task_dir.mkdir()
        run = task.get("run", "") or ""
        (task_dir / "run.sh").write_text(run if run.endswith("\n") else run + "\n")
        repo_key = task.get("repo", task_group.get("repo", defaults.get("repo")))
        repo_value = repos.get(repo_key)
        if isinstance(repo_value, dict):
            repo_url = repo_value.get("url")
            repo_branch = repo_value.get("branch")
        else:
            repo_url = repo_value
            repo_branch = None
        if not repo_url:
            raise MigrationError(f"task {task_id!r} references unknown repo {repo_key!r}")
        ref = task.get("branch", task_group.get("branch", defaults.get("branch", repo_branch or "main")))
        task_config = {
            "version": 4,
            "name": task_id,
            "retry_for": retry_for,
            "source": {"repo": repo_url, "ref": ref},
            "environment": {},
            "run": {
                "script": "run.sh",
                "args": [],
                "workers": _workers(task.get("workers", [0])),
            },
        }
        (task_dir / "task.yaml").write_text(yaml.safe_dump(task_config, sort_keys=False))
        needs = task.get("depends_on", []) or []
        if isinstance(needs, str):
            needs = [needs]
        manifest_entries.append(
            {"id": task_id, "file": f"tasks/{task_id}/task.yaml", **({"needs": needs} if needs else {})}
        )

    manifest_path = output_path / "manifest.yaml"
    manifest_path.write_text(yaml.safe_dump({"version": 4, "tasks": manifest_entries}, sort_keys=False))

    database = database or Database()
    job_ids = submit(manifest_path, queue_path, database=database, autostart=False)
    with database.transaction() as connection:
        for job_id, entry in zip(job_ids, manifest_entries):
            terminal = terminal_states[entry["id"]]
            if terminal:
                connection.execute(
                    "UPDATE jobs SET status=?, last_error=? WHERE id=?",
                    (terminal, "imported from legacy queue state" if terminal == "FAILED" else None, job_id),
                )
        # Re-evaluate dependencies after importing successful prerequisites.
    database.update_dependency_states(queue_name)

    return {
        "queue": str(queue_path),
        "manifest": str(manifest_path),
        "tasks": len(manifest_entries),
        "imported_jobs": job_ids,
        "legacy_worker_sha256": hashlib.sha256(worker_path.read_bytes()).hexdigest(),
        "legacy_tasks_sha256": hashlib.sha256(tasks_path.read_bytes()).hexdigest(),
        "legacy_state": str(state_path) if state_path.exists() else None,
        "queue_started": False,
    }
