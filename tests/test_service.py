from pathlib import Path

import pytest

from jobman.config import load_queue
from jobman.database import Database
from jobman.service import register_queue, relaunch_terminal_slot, start_queue, submit
from tests.test_config import write_queue, write_task


def test_queue_supervisor_uses_content_addressed_snapshot(tmp_path):
    queue_path = write_queue(tmp_path / "source")
    queue = load_queue(queue_path)
    db = Database(tmp_path / "state")
    snapshot = register_queue(db, queue)
    original_snapshot = snapshot.read_text()
    (queue_path.parent / "setup.sh").write_text("changed\n")
    queue_path.write_text(queue_path.read_text().replace("capacity: 1", "capacity: 2"))
    assert snapshot.read_text() == original_snapshot
    loaded_snapshot = load_queue(snapshot)
    assert loaded_snapshot.config.capacity == 1
    assert loaded_snapshot.bootstrap_scripts[0].read_text() == "echo ${VENV}\n"


def test_adopt_start_requires_registered_immutable_snapshot(monkeypatch, tmp_path):
    source = write_queue(tmp_path / "config")
    queue = load_queue(source)
    db = Database(tmp_path / "state")
    snapshot = register_queue(db, queue)
    monkeypatch.setattr("jobman.supervisor.QueueSupervisor.run", lambda self: 0)

    with pytest.raises(ValueError, match="immutable registered snapshot"):
        start_queue(source, database=db, foreground=True, adopt_existing=True)
    with pytest.raises(SystemExit) as stopped:
        start_queue(snapshot, database=db, foreground=True, adopt_existing=True)
    assert stopped.value.code == 0


def test_normal_start_refuses_to_reset_live_slots(monkeypatch, tmp_path):
    source = write_queue(tmp_path / "config")
    queue = load_queue(source)
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    monkeypatch.setattr("jobman.supervisor.QueueSupervisor.run", lambda self: 0)
    monkeypatch.setattr("jobman.service.queue_is_running", lambda name: False)

    with pytest.raises(SystemExit):  # every slot ABSENT: nothing to lose
        start_queue(source, database=db, foreground=True)
    db.update_resource(db.resources(queue.config.name)[0]["id"], "READY")
    with pytest.raises(ValueError, match="would delete them"):
        start_queue(source, database=db, foreground=True)
    with pytest.raises(SystemExit):
        start_queue(source, database=db, foreground=True, reset_existing=True)


def test_submitted_job_and_resource_names_have_user_prefix_once(tmp_path):
    queue_path = write_queue(tmp_path / "config", name="test-shared-queue")
    task_path = write_task(tmp_path / "task", name="download-model")
    db = Database(tmp_path / "state")

    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    job = db.jobs(job_id=job_id)[0]
    resource = db.resources("test-shared-queue")[0]

    assert job_id.startswith("test-j-")
    assert job["task_name"] == "test-download-model"
    assert resource["tpu_name"] == "test-jobman-shared-queue-1"


def test_queue_can_adopt_an_explicit_resource_prefix_and_index_range(tmp_path):
    queue_path = write_queue(
        tmp_path / "config",
        name="east5-v6e32-manual-holds",
        capacity=2,
        resource_name_prefix="us-east5-v6e-32-machine",
        resource_index_start=3,
    )
    db = Database(tmp_path / "state")

    register_queue(db, load_queue(queue_path))

    assert [row["tpu_name"] for row in db.resources("east5-v6e32-manual-holds")] == [
        "test-us-east5-v6e-32-machine-3",
        "test-us-east5-v6e-32-machine-4",
    ]


def test_relaunch_terminal_slot_advances_identity_and_requests_capacity(monkeypatch, tmp_path):
    queue_path = write_queue(tmp_path / "config")
    queue = load_queue(queue_path)
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    resource = db.resources(queue.config.name)[0]
    db.update_resource(resource["id"], "BUSY")

    class Runtime:
        def __init__(self):
            self.deleted = []
            self.requested = []
        def resource_states(self, name):
            if name == resource["tpu_name"]:
                return "PREEMPTED", "SUSPENDED"
            return "NOT_FOUND", "NOT_FOUND"
        def delete(self, name): self.deleted.append(name)
        def request_capacity(self, name): self.requested.append(name)

    runtime = Runtime()
    monkeypatch.setattr("jobman.service.queue_is_running", lambda _name: False)
    monkeypatch.setattr("jobman.cloud.CloudRuntime", lambda _queue: runtime)
    old, new, jobs = relaunch_terminal_slot(
        queue.config.name, 0, "test-us-central1-b-v6e8-machine-1", database=db
    )

    current = db.resource(resource["id"])
    assert (old, new, jobs) == (
        resource["tpu_name"], "test-us-central1-b-v6e8-machine-1", []
    )
    assert current["tpu_name"] == new
    assert current["generation"] == 1
    assert current["status"] == "PROVISIONING"
    assert runtime.deleted == [old]
    assert runtime.requested == [new]


def test_explicit_zone_machine_prefix_is_preserved(tmp_path):
    queue_path = write_queue(
        tmp_path / "config", name="legacy", capacity=2,
        resource_name_prefix="us-east5-b-v6e8-machine", resource_index_start=4,
    )
    db = Database(tmp_path / "state")
    register_queue(db, load_queue(queue_path))
    assert [row["tpu_name"] for row in db.resources("legacy")] == [
        "test-us-east5-b-v6e8-machine-4",
        "test-us-east5-b-v6e8-machine-5",
    ]


def test_controller_script_is_part_of_immutable_task_snapshot(tmp_path):
    queue_path = write_queue(tmp_path / "config")
    task_root = tmp_path / "task"
    task_root.mkdir(parents=True)
    controller = task_root / "controller.sh"
    controller.write_text("echo original-controller\n")
    task_path = write_task(
        task_root,
        controller={"script": "controller.sh", "restart": "on-failure"},
    )
    db = Database(tmp_path / "state")

    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    controller.write_text("echo changed-controller\n")

    snapshot = Path(db.jobs(job_id=job_id)[0]["snapshot_dir"])
    assert (snapshot / "controller.sh").read_text() == "echo original-controller\n"
    assert (snapshot / "controller.sh").stat().st_mode & 0o777 == 0o500


def test_submit_can_make_one_job_eligible_for_multiple_spot_queues(tmp_path):
    queue_a = write_queue(tmp_path / "zone-a", name="spot-zone-a")
    queue_b = write_queue(
        tmp_path / "zone-b",
        name="spot-zone-b",
        tpu={
            "zone": "us-central1-b",
            "accelerator": "v5p-16",
            "runtime_version": "v2-alpha-tpuv5",
            "spot": True,
        },
    )
    task = write_task(tmp_path / "task", name="portable")
    db = Database(tmp_path / "state")

    job_id = submit(task, [queue_a, queue_b], database=db, autostart=False)[0]

    assert db.eligible_queues(job_id) == ["spot-zone-a", "spot-zone-b"]
    assert db.jobs(job_id=job_id)[0]["queue_name"] == "spot-zone-a"
    assert db.jobs(queue_name="spot-zone-b", job_id=job_id)[0]["id"] == job_id


def test_submit_rejects_queue_pool_with_different_workload_contract(tmp_path):
    queue_a = write_queue(tmp_path / "zone-a", name="spot-zone-a")
    queue_b = write_queue(
        tmp_path / "zone-b",
        name="spot-zone-b",
        tpu={
            "zone": "us-central1-b",
            "accelerator": "v5p-32",
            "runtime_version": "v2-alpha-tpuv5",
            "spot": True,
        },
    )
    task = write_task(tmp_path / "task", name="portable")

    with pytest.raises(ValueError, match="tpu.accelerator"):
        submit(task, [queue_a, queue_b], database=Database(tmp_path / "state"), autostart=False)


def test_submit_rejects_cross_region_queue_pool(tmp_path):
    queue_a = write_queue(tmp_path / "zone-a", name="spot-central")
    queue_b = write_queue(
        tmp_path / "zone-b",
        name="spot-east",
        tpu={
            "zone": "us-east1-b",
            "accelerator": "v5p-16",
            "runtime_version": "v2-alpha-tpuv5",
            "spot": True,
        },
    )
    task = write_task(tmp_path / "task", name="portable")

    with pytest.raises(ValueError, match="TPU region"):
        submit(task, [queue_a, queue_b], database=Database(tmp_path / "state"), autostart=False)
