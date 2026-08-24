import hashlib
from pathlib import Path

import yaml

from jobman.database import Database
from jobman.migrate import migrate_legacy


def test_migration_preserves_scripts_and_legacy_files(tmp_path):
    worker = tmp_path / "worker.yaml"
    tasks = tmp_path / "tasks.yaml"
    state = tmp_path / "tasks_state.yaml"
    worker.write_text(
        yaml.safe_dump(
            {
                "job": {
                    "name": "legacy-${tpu.accelerator}", "remote_user": "alice",
                    "environment": {"KEEP": "${VENV}", "NUM_HOSTS": "${tpu.num_workers}"},
                    "queue": {"prefix": [{"name": "setup", "workers": "all", "required": True, "run": "echo ${VENV}\n"}]},
                },
                "tpu": {
                    "allocation_mode": "queued-resources", "accelerator": "v5p-16",
                    "zone": "us-central1-a", "version": "v2-alpha-tpuv5", "pricing": "spot",
                },
                "gcsfuse": {"bucket_name": "test_bucket", "mount_path": "/home/alice/bucket"},
                "ssh": {},
            }, sort_keys=False
        )
    )
    run = 'set -euo pipefail\necho "${VENV}"\n'
    tasks.write_text(
        yaml.safe_dump(
            {
                "repos": {"repo": "https://example.invalid/repo.git"},
                "defaults": {"repo": "repo", "branch": "main", "max_jobs": 1},
                "accelerators": {"v5p-16": {"tasks": [{"id": "task-a", "run": run}]}},
            }, sort_keys=False
        )
    )
    state.write_text(
        yaml.safe_dump({"tasks": {"task-a": {"done": True, "running": [], "history": [{"status": "completed"}]}}})
    )
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (worker, tasks, state)}
    db = Database(tmp_path / "db")
    report = migrate_legacy(worker, tasks, tmp_path / "v4", "24h", database=db)
    assert yaml.safe_load((tmp_path / "v4/queue.yaml").read_text())["version"] == 4
    assert yaml.safe_load((tmp_path / "v4/manifest.yaml").read_text())["version"] == 4
    assert yaml.safe_load((tmp_path / "v4/tasks/task-a/task.yaml").read_text())["version"] == 4
    assert (tmp_path / "v4/tasks/task-a/run.sh").read_text() == run
    assert "${VENV}" in (tmp_path / "v4/setup/bootstrap-01-setup.sh").read_text()
    assert db.jobs(job_id=report["imported_jobs"][0])[0]["status"] == "SUCCEEDED"
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (worker, tasks, state)}


def test_current_pass64_config_converts_without_touching_sources(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    worker = repo / "config/pass64_v5p64_jobman.yaml"
    tasks = repo / "config/pass64_v5p64_tasks.yaml"
    before = (hashlib.sha256(worker.read_bytes()).hexdigest(), hashlib.sha256(tasks.read_bytes()).hexdigest())
    db = Database(tmp_path / "db")
    report = migrate_legacy(worker, tasks, tmp_path / "converted", "7d", database=db)
    assert report["tasks"] >= 20
    converted_run = tmp_path / "converted/tasks/qwen3vl8b_instruct_cv_bench_pass64_native/run.sh"
    assert 'NUM_HOSTS="$NUM_HOSTS"' in converted_run.read_text()
    assert before == (hashlib.sha256(worker.read_bytes()).hexdigest(), hashlib.sha256(tasks.read_bytes()).hexdigest())
