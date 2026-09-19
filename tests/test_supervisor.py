import time
from pathlib import Path

from jobman.cloud import CloudError, PermanentCloudError, TaskResult
from jobman.config import load_queue, parse_duration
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


def test_permanent_prepare_failure_retries_same_tpu_without_deleting(
    monkeypatch, tmp_path
):
    queue_path = write_queue(tmp_path / "config", prepare_retries=2)
    task_path = write_task(tmp_path / "task")
    queue = load_queue(queue_path)
    db = Database(tmp_path / "state")
    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    db.mark_queue(queue.config.name, "RUNNING")
    supervisor = QueueSupervisor(queue, db)
    monkeypatch.setattr(supervisor, "_backoff", lambda _attempt: 0)

    class EventuallyPreparedCloud(FakeCloud):
        def __init__(self):
            super().__init__()
            self.prepare_calls = 0

        def ensure_ready(self, name, **kwargs):
            return None

        def prepare(self, name, log_dir):
            self.prepare_calls += 1
            if self.prepare_calls < 3:
                raise PermanentCloudError("remote setup not ready")

        def run_task(self, **kwargs):
            supervisor.stop_event.set()
            return TaskResult("SUCCEEDED", "ok", {0: {"returncode": 0}})

    cloud = EventuallyPreparedCloud()
    supervisor.cloud = cloud
    resource = db.resources(queue.config.name)[0]
    supervisor._slot(resource["id"])

    assert cloud.prepare_calls == 3
    assert cloud.deleted == []
    assert db.jobs(job_id=job_id)[0]["status"] == "SUCCEEDED"


def test_permanent_prepare_failure_stops_after_retry_limit(monkeypatch, tmp_path):
    queue = load_queue(write_queue(tmp_path / "config", prepare_retries=2))
    supervisor = QueueSupervisor(queue, Database(tmp_path / "state"))
    monkeypatch.setattr(supervisor, "_backoff", lambda _attempt: 0)

    class NeverPreparedCloud(FakeCloud):
        def __init__(self):
            super().__init__()
            self.prepare_calls = 0

        def prepare(self, name, log_dir):
            self.prepare_calls += 1
            raise PermanentCloudError("invalid bootstrap")

    cloud = NeverPreparedCloud()
    supervisor.cloud = cloud

    try:
        supervisor._prepare_with_retries(
            "test-tpu", tmp_path / "logs", deadline=time.time() + 3600
        )
    except PermanentCloudError as exc:
        assert str(exc) == "invalid bootstrap"
    else:
        raise AssertionError("preparation retry limit did not preserve terminal error")

    assert cloud.prepare_calls == 3
    assert cloud.deleted == []


def test_permanent_prepare_failure_does_not_retry_past_job_deadline(
    monkeypatch, tmp_path
):
    queue = load_queue(write_queue(tmp_path / "config", prepare_retries=20))
    supervisor = QueueSupervisor(queue, Database(tmp_path / "state"))
    monkeypatch.setattr(supervisor, "_backoff", lambda _attempt: 0)

    class DeadlineCloud(FakeCloud):
        def __init__(self):
            super().__init__()
            self.prepare_calls = 0

        def prepare(self, name, log_dir):
            self.prepare_calls += 1
            raise PermanentCloudError("invalid bootstrap")

    cloud = DeadlineCloud()
    supervisor.cloud = cloud

    try:
        supervisor._prepare_with_retries(
            "test-tpu", tmp_path / "logs", deadline=time.time() - 1
        )
    except PermanentCloudError:
        pass
    else:
        raise AssertionError("expired task deadline allowed another preparation retry")

    assert cloud.prepare_calls == 1
    assert cloud.deleted == []

def test_transient_cleanup_error_quarantines_only_failed_slot(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    db.mark_queue(queue.config.name, "RUNNING")
    resource = db.resources(queue.config.name)[0]
    supervisor = QueueSupervisor(queue, db)

    class FailingCloud:
        def delete(self, name):
            raise CloudError("Operation was aborted since resource creation failed")

    supervisor.cloud = FailingCloud()
    assert not supervisor._delete_resource(resource["id"], resource["tpu_name"])
    assert db.resource(resource["id"])["status"] == "ERROR"
    assert db.queue(queue.config.name)["status"] == "RUNNING"
    assert supervisor.fatal_error is None
    assert not supervisor.stop_event.is_set()


def test_cleanup_permission_error_stops_queue(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    resource = db.resources(queue.config.name)[0]
    supervisor = QueueSupervisor(queue, db)

    class DeniedCloud:
        def delete(self, name):
            raise PermanentCloudError("PERMISSION_DENIED")

    supervisor.cloud = DeniedCloud()
    assert not supervisor._delete_resource(resource["id"], resource["tpu_name"])
    assert db.resource(resource["id"])["status"] == "ERROR"
    assert supervisor.fatal_error
    assert supervisor.stop_event.is_set()


def test_cleanup_failure_while_stopping_is_not_reported_as_stopped(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    db.mark_queue(queue.config.name, "STOPPING")
    resource = db.resources(queue.config.name)[0]
    supervisor = QueueSupervisor(queue, db)

    class FailingCloud:
        def delete(self, name):
            raise CloudError("API unavailable")

    supervisor.cloud = FailingCloud()
    assert not supervisor._delete_resource(resource["id"], resource["tpu_name"])
    assert db.resource(resource["id"])["status"] == "ERROR"
    assert supervisor.fatal_error


def test_slot_retries_cleanup_before_reserving_or_provisioning_job(monkeypatch, tmp_path):
    queue_path = write_queue(tmp_path / "config")
    task_path = write_task(tmp_path / "task")
    queue = load_queue(queue_path)
    db = Database(tmp_path / "state")
    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    db.mark_queue(queue.config.name, "RUNNING")
    resource = db.resources(queue.config.name)[0]
    db.update_resource(resource["id"], "ERROR", error="cleanup incomplete")
    supervisor = QueueSupervisor(queue, db)
    events = []
    waits = []
    monkeypatch.setattr(supervisor.stop_event, "wait", lambda seconds: waits.append(seconds))

    class RecoveringCloud(FakeCloud):
        def delete(self, name):
            assert db.jobs(job_id=job_id)[0]["status"] == "QUEUED"
            events.append("delete")
            if len(events) < 3:
                raise CloudError("cleanup incomplete")

        def ensure_ready(self, name, **kwargs):
            events.append("provision")

        def prepare(self, name, log_dir):
            events.append("prepare")

        def run_task(self, **kwargs):
            events.append("run")
            supervisor.stop_event.set()
            return TaskResult("SUCCEEDED", "ok", {0: {"returncode": 0}})

    supervisor.cloud = RecoveringCloud()
    supervisor._slot(resource["id"])
    assert events == ["delete", "delete", "delete", "provision", "prepare", "run"]
    assert len(waits) == 2
    assert 24 <= waits[0] <= 36
    assert 48 <= waits[1] <= 72
    assert supervisor.fatal_error is None
    assert db.jobs(job_id=job_id)[0]["status"] == "SUCCEEDED"


def test_startup_cleanup_error_does_not_prevent_healthy_slot_dispatch(monkeypatch, tmp_path):
    queue = load_queue(write_queue(tmp_path / "config", capacity=2))
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    resources = db.resources(queue.config.name)
    failed = resources[0]
    db.update_resource(failed["id"], "ERROR", error="previous failed cleanup")
    supervisor = QueueSupervisor(queue, db)
    visited = []

    class PendingCleanupCloud:
        def validate_bucket_region(self):
            pass

        def resource_states(self, name):
            return "NOT_FOUND", "FAILED"

        def delete(self, name):
            assert name == failed["tpu_name"]
            raise CloudError("cleanup incomplete")

    def inspect_slot(resource_id):
        assert db.queue(queue.config.name)["status"] == "RUNNING"
        assert supervisor.fatal_error is None
        visited.append(resource_id)

    supervisor.cloud = PendingCleanupCloud()
    monkeypatch.setattr(supervisor, "_slot", inspect_slot)
    assert supervisor.run() == 0
    assert sorted(visited) == sorted(row["id"] for row in resources)
    assert db.resource(failed["id"])["status"] == "ERROR"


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


def test_slot_prepares_capacity_before_claiming_the_job(tmp_path):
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
            job = db.jobs(job_id=job_id)[0]
            assert job["status"] == "QUEUED"
            assert job["current_resource"] is None
            resource = db.resources(queue.config.name)[0]
            assert resource["status"] == "PREPARING"

        def run_task(self, **kwargs):
            supervisor.stop_event.set()
            return TaskResult("SUCCEEDED", "ok", {0: {"returncode": 0}})

    supervisor.cloud = ObserveCloud()
    supervisor._slot(db.resources(queue.config.name)[0]["id"])


def test_slot_revalidates_cached_ready_resource_before_starting_attempt(tmp_path):
    queue_path = write_queue(tmp_path / "config")
    task_path = write_task(tmp_path / "task")
    queue = load_queue(queue_path)
    db = Database(tmp_path / "state")
    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    db.mark_queue(queue.config.name, "RUNNING")
    resource = db.resources(queue.config.name)[0]
    db.update_resource(resource["id"], "READY")
    supervisor = QueueSupervisor(queue, db)
    events = []

    class StaleReadyCloud(FakeCloud):
        def node_is_ready(self, name):
            events.append("revalidate")
            return False

        def ensure_ready(self, name, **kwargs):
            events.append("provision")

        def prepare(self, name, log_dir):
            events.append("prepare")

        def run_task(self, **kwargs):
            events.append("run")
            supervisor.stop_event.set()
            return TaskResult("SUCCEEDED", "ok", {0: {"returncode": 0}})

    supervisor.cloud = StaleReadyCloud()
    supervisor._slot(resource["id"])

    assert events == ["revalidate", "provision", "prepare", "run"]
    assert db.jobs(job_id=job_id)[0]["status"] == "SUCCEEDED"


def test_retryable_prepare_failure_leaves_work_claimable(tmp_path):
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
    assert job["status"] == "QUEUED"
    assert job["current_resource"] is None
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


def test_capacity_worker_retries_disk_full_without_deleting(monkeypatch, tmp_path):
    import errno
    queue = load_queue(write_queue(tmp_path / "config"))
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    supervisor = QueueSupervisor(queue, db)
    resource = db.resources(queue.config.name)[0]
    calls = []
    def slot(resource_id):
        calls.append(resource_id)
        if len(calls) == 1:
            raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(supervisor, "_slot", slot)
    monkeypatch.setattr(supervisor.stop_event, "wait", lambda seconds: False)
    supervisor.cloud = FakeCloud()
    supervisor._slot_worker(resource["id"])
    assert calls == [resource["id"], resource["id"]]
    assert supervisor.cloud.deleted == []


def test_disk_full_does_not_restart_ambiguous_active_attempt(monkeypatch, tmp_path):
    import errno
    queue = load_queue(write_queue(tmp_path / "config"))
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    supervisor = QueueSupervisor(queue, db)
    resource = db.resources(queue.config.name)[0]
    calls = []
    def slot(resource_id):
        calls.append(resource_id)
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(supervisor, "_slot", slot)
    monkeypatch.setattr(db, "jobs", lambda **kwargs: [
        {"current_resource": resource["id"], "status": "RUNNING"}
    ])
    waits = []
    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            supervisor.stop_event.set()
            return True
        return False
    monkeypatch.setattr(supervisor.stop_event, "wait", wait)
    supervisor._slot_worker(resource["id"])
    assert calls == [resource["id"]]


def test_adopt_existing_preserves_live_slot_without_cleanup(tmp_path):
    queue = load_queue(write_queue(tmp_path / "config"))
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    resource = db.resources(queue.config.name)[0]
    db.update_resource(resource["id"], "READY")
    supervisor = QueueSupervisor(queue, db, adopt_existing=True)

    class LiveCloud(FakeCloud):
        def resource_states(self, name):
            return "READY", "ACTIVE"

    supervisor.cloud = LiveCloud()
    normal, adopted = supervisor._adopt_startup_resources()

    assert normal == []
    assert adopted == [resource["id"]]
    assert db.resource(resource["id"])["status"] == "READY"
    assert supervisor.cloud.deleted == []


def test_adopt_existing_preserves_freshly_absent_slot_for_explicit_recovery(tmp_path):
    queue_path = write_queue(tmp_path / "config")
    task_path = write_task(tmp_path / "task")
    queue = load_queue(queue_path)
    db = Database(tmp_path / "state")
    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    resource = db.resources(queue.config.name)[0]
    db.update_resource(resource["id"], "READY")
    db.reserve_job(queue.config.name, resource["id"], parse_duration)
    db.start_attempt(job_id, resource["id"])
    db.update_resource(resource["id"], "BUSY")
    supervisor = QueueSupervisor(queue, db, adopt_existing=True)

    class AbsentCloud(FakeCloud):
        def resource_states(self, name):
            return "NOT_FOUND", "NOT_FOUND"

    supervisor.cloud = AbsentCloud()
    normal, adopted = supervisor._adopt_startup_resources()

    assert normal == []
    assert adopted == [resource["id"]]
    assert db.resource(resource["id"])["status"] == "BUSY"
    assert db.jobs(job_id=job_id)[0]["status"] == "RUNNING"
    assert supervisor.cloud.deleted == []


def test_restart_preserves_pending_capacity_but_not_live_or_unknown_vm(tmp_path):
    queue = load_queue(write_queue(tmp_path / "config"))
    db = Database(tmp_path / "state")
    register_queue(db, queue)
    supervisor = QueueSupervisor(queue, db)
    resource = db.resources(queue.config.name)[0]
    class PendingCloud(FakeCloud):
        states = ("NOT_FOUND", "PROVISIONING")
        def resource_states(self, name):
            return self.states
    cloud = PendingCloud()
    supervisor.cloud = cloud
    db.update_resource(resource["id"], "ERROR", error="old cleanup failed")
    assert supervisor._resume_pending_capacity(db.resource(resource["id"]))
    assert db.resource(resource["id"])["status"] == "PROVISIONING"
    assert db.resource(resource["id"])["error"] is None
    for vm in ["READY", "UNKNOWN"]:
        cloud.states = (vm, "PROVISIONING")
        assert not supervisor._resume_pending_capacity(db.resource(resource["id"]))
    assert cloud.deleted == []
