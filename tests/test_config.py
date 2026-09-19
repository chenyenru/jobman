from pathlib import Path

import pytest
import yaml

from jobman.config import ConfigError, infer_num_workers, load_queue, load_submission, parse_duration


def write_queue(root: Path, **updates) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "setup.sh").write_text("echo ${VENV}\n")
    value = {
        "version": 4,
        "name": "test-queue",
        "capacity": 1,
        "idle_timeout": "10m",
        "tpu": {
            "zone": "us-central1-a",
            "accelerator": "v5p-16",
            "runtime_version": "v2-alpha-tpuv5",
            "spot": True,
        },
        "storage": {"bucket": "test_bucket", "mount": "/home/test/bucket"},
        "remote": {"user": "test", "files": []},
        "environment": {"LITERAL": "${VENV}"},
        "bootstrap": [{"script": "setup.sh", "workers": "all"}],
    }
    value.update(updates)
    path = root / "queue.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


def write_task(root: Path, name: str = "task-a", **updates) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "run.sh").write_text("echo \"${VENV}\"\n")
    value = {
        "version": 4,
        "name": name,
        "retry_for": "24h",
        "source": {"repo": "https://example.invalid/repo.git", "ref": "main"},
        "environment": {"VENV": "${VENV}"},
        "run": {"script": "run.sh", "workers": [0]},
    }
    value.update(updates)
    path = root / "task.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


def test_valid_config_preserves_literal_shell_values(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    task_path = write_task(tmp_path / "task")
    entries = load_submission(task_path, num_workers=2)
    assert queue.config.environment["LITERAL"] == "${VENV}"
    assert entries[0].task.config.environment["VENV"] == "${VENV}"
    assert entries[0].task.script.read_text() == 'echo "${VENV}"\n'


def test_preinstalled_source_is_explicit_and_strict(tmp_path):
    path = write_task(tmp_path / "valid", source={"mode": "preinstalled"})
    assert load_submission(path, num_workers=2)[0].task.config.source.mode == "preinstalled"
    for index, source in enumerate((None, {}, {"mode": "preinstalled", "repo": "ignored"})):
        path = write_task(tmp_path / str(index), source=source)
        with pytest.raises(ConfigError):
            load_submission(path, num_workers=2)


def test_queue_preparation_retries_are_bounded(tmp_path):
    assert load_queue(write_queue(tmp_path / "default")).config.prepare_retries == 3
    assert load_queue(
        write_queue(tmp_path / "disabled", prepare_retries=0)
    ).config.prepare_retries == 0
    with pytest.raises(ConfigError, match="less than or equal to 20"):
        load_queue(write_queue(tmp_path / "too-many", prepare_retries=21))


def test_v4_is_the_only_supported_schema_version(tmp_path):
    queue = write_queue(tmp_path / "queue", version=3)
    with pytest.raises(ConfigError, match="Input should be 4"):
        load_queue(queue)

    task = write_task(tmp_path / "task", version=3)
    with pytest.raises(ConfigError, match="Input should be 4"):
        load_submission(task, num_workers=2)


@pytest.mark.parametrize("value,seconds", [("0s", 0), ("30s", 30), ("10m", 600), ("24h", 86400), ("2d", 172800)])
def test_duration_parser(value, seconds):
    assert parse_duration(value) == seconds


def test_invalid_duration_and_unsafe_mount_are_rejected(tmp_path):
    with pytest.raises(ConfigError):
        parse_duration("2 hours")
    path = write_queue(tmp_path, storage={"bucket": "test_bucket", "mount": "/"})
    with pytest.raises(ConfigError, match="safe absolute"):
        load_queue(path)
    zero = write_task(tmp_path / "zero", retry_for="0s")
    with pytest.raises(ConfigError, match="greater than zero"):
        load_submission(zero, num_workers=2)


def test_unknown_keys_and_yaml_anchors_are_rejected(tmp_path):
    task = write_task(tmp_path / "task", surprise=True)
    with pytest.raises(ConfigError, match="extra_forbidden"):
        load_submission(task, num_workers=2)
    queue = tmp_path / "anchored.yaml"
    queue.write_text("version: &version 4\nname: q\ncopy: *version\n")
    with pytest.raises(ConfigError, match="anchors"):
        load_queue(queue)


def test_manifest_cycle_missing_script_and_worker_range_are_rejected(tmp_path):
    task_a = write_task(tmp_path / "a", "a")
    task_b = write_task(tmp_path / "b", "b")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "version": 4,
                "tasks": [
                    {"id": "a", "file": str(task_a), "needs": ["b"]},
                    {"id": "b", "file": str(task_b), "needs": ["a"]},
                ],
            }
        )
    )
    with pytest.raises(ConfigError, match="cycle"):
        load_submission(manifest, num_workers=2)
    task_a.unlink()
    manifest.write_text(
        yaml.safe_dump({"version": 4, "tasks": [{"id": "a", "file": str(task_a)}]})
    )
    with pytest.raises(ConfigError, match="task file not found"):
        load_submission(manifest, num_workers=2)
    too_many = write_task(tmp_path / "c", "c", run={"script": "run.sh", "workers": [2]})
    with pytest.raises(ConfigError, match="worker index"):
        load_submission(too_many, num_workers=2)


def test_worker_inference():
    assert infer_num_workers("v5p-64") == 8
    assert infer_num_workers("v5e-32") == 8
    assert infer_num_workers("v6e-8") == 1


def test_controller_workload_is_optional_and_resolved(tmp_path):
    root = tmp_path / "task"
    root.mkdir(parents=True)
    (root / "controller.sh").write_text("echo controller\n")
    task_path = write_task(
        root,
        controller={
            "script": "controller.sh",
            "args": ["--resume"],
            "restart": "on-failure",
            "restart_delay": "45s",
            "max_restarts": 3,
        },
    )

    task = load_submission(task_path, num_workers=2)[0].task

    assert task.controller_script == (root / "controller.sh").resolve()
    assert task.config.controller.restart == "on-failure"
    assert task.config.controller.restart_delay == "45s"
    assert task.config.controller.max_restarts == 3


def test_controller_workload_rejects_missing_script_and_bad_policy(tmp_path):
    missing = write_task(
        tmp_path / "missing",
        controller={"script": "controller.sh"},
    )
    with pytest.raises(ConfigError, match="controller script not found"):
        load_submission(missing, num_workers=2)

    root = tmp_path / "bad-policy"
    root.mkdir(parents=True)
    (root / "controller.sh").write_text("true\n")
    invalid = write_task(
        root,
        controller={"script": "controller.sh", "restart": "sometimes"},
    )
    with pytest.raises(ConfigError, match="never.*on-failure.*always"):
        load_submission(invalid, num_workers=2)
