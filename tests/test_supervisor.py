import time
from pathlib import Path

from jobman.cloud import CloudError, TaskResult
from jobman.config import load_queue
from jobman.database import Database
from jobman.service import register_queue, submit
from jobman.supervisor import QueueSupervisor
from tests.test_config import write_queue
from tests.test_config import write_task


class FakeCloud:
    def __init__(self):
        self.deleted = []

    def delete(self, name):
        self.deleted.append(name)


def test_idle_ready_resource_is_deleted(monkeypatch, tmp_path):
    queue = load_queue(write_queue(tmp_path, idle_timeout="0s"))
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    db.mark_queue(queue.config.name, "RUNNING")
    resource = db.resources(queue.config.name)[0]
    db.update_resource(resource["id"], "READY", idle_since=time.time() - 10)
    supervisor = QueueSupervisor(queue, db)
    fake = FakeCloud()
    supervisor.cloud = fake

    def one_sleep(_seconds):
        supervisor.stop_event.set()

    monkeypatch.setattr("jobman.supervisor.time.sleep", one_sleep)
    supervisor._slot(resource["id"])
    assert fake.deleted == [resource["tpu_name"]]
    assert db.resource(resource["id"])["status"] == "ABSENT"


def test_delete_failure_is_not_reported_as_absent(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    resource = db.resources(queue.config.name)[0]
    db.update_resource(resource["id"], "READY")
    supervisor = QueueSupervisor(queue, db)

    class FailingCloud:
        def delete(self, name):
            raise RuntimeError("API unavailable")

    supervisor.cloud = FailingCloud()
    assert supervisor._delete_resource(resource["id"], resource["tpu_name"]) is False
    assert db.resource(resource["id"])["status"] == "ERROR"
    assert supervisor.fatal_error


def test_backoff_is_bounded(monkeypatch):
    monkeypatch.setattr("jobman.supervisor.random.uniform", lambda _a, _b: 1.0)
    assert QueueSupervisor._backoff(0) == 30
    assert QueueSupervisor._backoff(1) == 60
    assert QueueSupervisor._backoff(100) == 600


def test_slot_dispatches_snapshotted_task_to_success(tmp_path):
    queue_path = write_queue(tmp_path / "config")
    task_path = write_task(tmp_path / "task")
    queue = load_queue(queue_path)
    db = Database(tmp_path / "state")
    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    db.mark_queue(queue.config.name, "RUNNING")
    supervisor = QueueSupervisor(queue, db)

    class SuccessfulCloud(FakeCloud):
        def ensure_ready(self, name, **kwargs):
            return None

        def prepare(self, name, log_dir):
            return None

        def run_task(self, **kwargs):
            supervisor.stop_event.set()
            return TaskResult("SUCCEEDED", "ok", {0: {"returncode": 0}})

    supervisor.cloud = SuccessfulCloud()
    resource = db.resources(queue.config.name)[0]
    supervisor._slot(resource["id"])
    assert db.jobs(job_id=job_id)[0]["status"] == "SUCCEEDED"
    assert db.attempts(job_id)[0]["outcome"] == "SUCCEEDED"


def test_slot_reports_preparing_after_cloud_is_ready(tmp_path):
    queue_path = write_queue(tmp_path / "config")
    task_path = write_task(tmp_path / "task")
    queue = load_queue(queue_path)
    db = Database(tmp_path / "state")
    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    db.mark_queue(queue.config.name, "RUNNING")
    supervisor = QueueSupervisor(queue, db)

    class ObserveCloud(FakeCloud):
        def ensure_ready(self, name, **kwargs):
            return None

        def prepare(self, name, log_dir):
            assert db.jobs(job_id=job_id)[0]["status"] == "PREPARING"
            resource = db.resources(queue.config.name)[0]
            assert resource["status"] == "PREPARING"

        def run_task(self, **kwargs):
            supervisor.stop_event.set()
            return TaskResult("SUCCEEDED", "ok", {0: {"returncode": 0}})

    supervisor.cloud = ObserveCloud()
    supervisor._slot(db.resources(queue.config.name)[0]["id"])


def test_retryable_prepare_failure_requeues_without_stopping_queue(tmp_path):
    queue_path = write_queue(tmp_path / "config")
    task_path = write_task(tmp_path / "task")
    queue = load_queue(queue_path)
    db = Database(tmp_path / "state")
    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    db.mark_queue(queue.config.name, "RUNNING")
    supervisor = QueueSupervisor(queue, db)

    class PreemptedDuringPrepareCloud(FakeCloud):
        def ensure_ready(self, name, **kwargs):
            return None

        def prepare(self, name, log_dir):
            raise CloudError("bootstrap preparation lost worker 1")

        def delete(self, name):
            super().delete(name)
            supervisor.stop_event.set()

    cloud = PreemptedDuringPrepareCloud()
    supervisor.cloud = cloud
    resource = db.resources(queue.config.name)[0]
    supervisor._slot(resource["id"])

    job = db.jobs(job_id=job_id)[0]
    assert job["status"] == "RETRY_WAIT"
    assert "lost worker 1" in job["last_error"]
    assert db.attempts(job_id) == []
    assert db.resource(resource["id"])["status"] == "ABSENT"
    assert cloud.deleted == [resource["tpu_name"]]
    assert supervisor.fatal_error is None


def test_slot_supervises_controller_without_coupling_it_to_remote_task(tmp_path):
    queue_path = write_queue(tmp_path / "config")
    task_root = tmp_path / "task"
    task_root.mkdir(parents=True)
    (task_root / "controller.sh").write_text(
        "echo controller tpu=$TPU_NAME queue=$JOBMAN_QUEUE_NAME state=$JOBMAN_STATE_DIR\n"
    )
    task_path = write_task(
        task_root,
        controller={
            "script": "controller.sh",
            "restart": "on-failure",
            "restart_delay": "0s",
        },
    )
    queue = load_queue(queue_path)
    db = Database(tmp_path / "state")
    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    db.mark_queue(queue.config.name, "RUNNING")
    supervisor = QueueSupervisor(queue, db)

    class ControllerCloud(FakeCloud):
        num_workers = 2

        def ensure_ready(self, name, **kwargs):
            return None

        def prepare(self, name, log_dir):
            return None

        def run_task(self, **kwargs):
            deadline = time.time() + 3
            while time.time() < deadline:
                if db.attempts(job_id)[-1]["controller_status"] == "SUCCEEDED":
                    break
                time.sleep(0.01)
            assert db.attempts(job_id)[-1]["controller_status"] == "SUCCEEDED"
            supervisor.stop_event.set()
            return TaskResult("SUCCEEDED", "remote hold ended", {0: {"returncode": 0}})

    supervisor.cloud = ControllerCloud()
    supervisor._slot(db.resources(queue.config.name)[0]["id"])

    attempt = db.attempts(job_id)[0]
    assert attempt["outcome"] == "SUCCEEDED"
    assert attempt["controller_status"] == "SUCCEEDED"
    controller_log = Path(attempt["log_dir"]) / "controller.log"
    assert "controller tpu=test-jobman-queue-1" in controller_log.read_text()
    assert f"state={db.root}" in controller_log.read_text()
