import json
import threading

import pytest

from jobman.config import parse_duration
from jobman.database import Database


def register(db: Database):
    db.register_queue(name="q", config_path="/q.yaml", config_json="{}", config_hash="abc")
    db.ensure_resources("q", 2, user="test")


def register_queue(db: Database, name: str):
    db.register_queue(
        name=name,
        config_path=f"/{name}.yaml",
        config_json="{}",
        config_hash=f"hash-{name}",
    )
    db.ensure_resources(name, 1, user="test")


def entry(alias: str, needs=()):
    return {
        "submission_id": alias,
        "task_name": alias,
        "task_json": json.dumps({"retry_for": "1h"}),
        "snapshot_dir": f"/snapshot/{alias}",
        "needs": list(needs),
    }


def test_dependency_success_and_failure_propagation(tmp_path):
    db = Database(tmp_path)
    register(db)
    first, second = db.create_submission(
        "q", [entry("first"), entry("second", ["first"])], user="test"
    )
    assert db.jobs(job_id=first)[0]["status"] == "QUEUED"
    assert db.jobs(job_id=second)[0]["status"] == "WAITING"
    with db.transaction() as connection:
        connection.execute("UPDATE jobs SET status='SUCCEEDED' WHERE id=?", (first,))
    db.update_dependency_states("q")
    assert db.jobs(job_id=second)[0]["status"] == "QUEUED"

    third, fourth = db.create_submission(
        "q", [entry("third"), entry("fourth", ["third"])], user="test"
    )
    with db.transaction() as connection:
        connection.execute("UPDATE jobs SET status='FAILED' WHERE id=?", (third,))
    db.update_dependency_states("q")
    assert db.jobs(job_id=fourth)[0]["status"] == "BLOCKED"


def test_transactional_claim_allows_only_one_slot(tmp_path):
    db = Database(tmp_path)
    register(db)
    db.create_submission("q", [entry("only")], user="test")
    claimed = []

    def reserve(resource):
        row = db.reserve_job("q", resource, parse_duration)
        claimed.append(row["id"] if row else None)

    threads = [threading.Thread(target=reserve, args=(f"q:{index}",)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(value is not None for value in claimed) == 1


def test_transactional_claim_across_eligible_queues_allows_only_one_slot(tmp_path):
    db = Database(tmp_path)
    register_queue(db, "zone-a")
    register_queue(db, "zone-b")
    job_id = db.create_submission(
        "zone-a",
        [entry("portable")],
        user="test",
        eligible_queue_names=["zone-a", "zone-b"],
    )[0]
    claimed = []

    def reserve(queue_name):
        row = db.reserve_job(queue_name, f"{queue_name}:0", parse_duration)
        claimed.append((queue_name, row["id"] if row else None))

    threads = [
        threading.Thread(target=reserve, args=(queue_name,))
        for queue_name in ("zone-a", "zone-b")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    winners = [(queue_name, claimed_id) for queue_name, claimed_id in claimed if claimed_id]
    assert len(winners) == 1
    assert winners[0][1] == job_id
    assert db.eligible_queues(job_id) == ["zone-a", "zone-b"]
    assert db.jobs(queue_name="zone-b", job_id=job_id)[0]["id"] == job_id


def test_preempted_attempt_can_move_to_another_eligible_queue(monkeypatch, tmp_path):
    clock = {"now": 1000.0}
    monkeypatch.setattr("jobman.database.time.time", lambda: clock["now"])
    db = Database(tmp_path)
    register_queue(db, "zone-a")
    register_queue(db, "zone-b")
    job_id = db.create_submission(
        "zone-a",
        [entry("portable")],
        user="test",
        eligible_queue_names=["zone-a", "zone-b"],
    )[0]

    db.reserve_job("zone-a", "zone-a:0", parse_duration)
    db.start_attempt(job_id, "zone-a:0")
    clock["now"] = 1010
    assert db.finish_attempt(
        job_id,
        outcome="PREEMPTED",
        detail="spot capacity reclaimed",
        worker_results={},
        backoff_seconds=0,
    ) == "RETRY_WAIT"

    claimed = db.reserve_job("zone-b", "zone-b:0", parse_duration)
    assert claimed["id"] == job_id
    db.start_attempt(job_id, "zone-b:0")
    assert [row["resource_id"] for row in db.attempts(job_id)] == [
        "zone-a:0",
        "zone-b:0",
    ]
    assert db.recover_active_jobs("zone-a") == []
    assert [row["id"] for row in db.recover_active_jobs("zone-b")] == [job_id]


def test_recover_active_resource_only_releases_selected_slot(monkeypatch, tmp_path):
    clock = {"now": 1000.0}
    monkeypatch.setattr("jobman.database.time.time", lambda: clock["now"])
    db = Database(tmp_path)
    register(db)
    first, second = db.create_submission(
        "q", [entry("first"), entry("second")], user="test"
    )
    db.reserve_job("q", "q:0", parse_duration)
    db.start_attempt(first, "q:0")
    db.reserve_job("q", "q:1", parse_duration)
    db.start_attempt(second, "q:1")

    recovered = db.recover_active_resource("q:0", "verified missing")

    assert [row["id"] for row in recovered] == [first]
    assert db.jobs(job_id=first)[0]["status"] == "RETRY_WAIT"
    assert db.jobs(job_id=first)[0]["current_resource"] is None
    assert db.attempts(first)[0]["outcome"] == "INFRA_ERROR"
    assert db.resource("q:0")["status"] == "ABSENT"
    assert db.jobs(job_id=second)[0]["status"] == "RUNNING"
    assert db.jobs(job_id=second)[0]["current_resource"] == "q:1"


def test_eligible_queues_can_race_capacity_before_one_claims(monkeypatch, tmp_path):
    clock = {"now": 1000.0}
    monkeypatch.setattr("jobman.database.time.time", lambda: clock["now"])
    db = Database(tmp_path)
    register_queue(db, "zone-a")
    register_queue(db, "zone-b")
    job_id = db.create_submission(
        "zone-a",
        [entry("portable")],
        user="test",
        eligible_queue_names=["zone-a", "zone-b"],
    )[0]

    demand_a = db.request_capacity("zone-a", "zone-a:0", parse_duration)
    clock["now"] = 1001
    demand_b = db.request_capacity("zone-b", "zone-b:0", parse_duration)

    assert demand_a["id"] == demand_b["id"] == job_id
    assert demand_a["retry_deadline"] == demand_b["retry_deadline"] == 4600
    winner = db.reserve_job("zone-b", "zone-b:0", parse_duration)
    assert winner["id"] == job_id
    assert not db.capacity_request_is_active("zone-a:0")
    assert not db.capacity_request_is_active("zone-b:0")


def test_one_queue_does_not_request_duplicate_capacity_for_one_job(tmp_path):
    db = Database(tmp_path)
    register(db)
    job_id = db.create_submission("q", [entry("only")], user="test")[0]

    assert db.request_capacity("q", "q:0", parse_duration)["id"] == job_id
    assert db.request_capacity("q", "q:1", parse_duration) is None
    assert db.cancel_job(job_id) == "CANCELLED"
    assert not db.capacity_request_is_active("q:0")


def test_existing_jobs_are_backfilled_into_their_original_queue(tmp_path):
    db = Database(tmp_path)
    register(db)
    job_id = db.create_submission("q", [entry("legacy-v4")], user="test")[0]
    with db.transaction() as connection:
        connection.execute("DROP TABLE job_queues")

    reopened = Database(tmp_path)

    assert reopened.eligible_queues(job_id) == ["q"]


def test_manifest_fifo_order_is_explicit(tmp_path):
    db = Database(tmp_path)
    register(db)
    first, second = db.create_submission(
        "q", [entry("first"), entry("second")], user="test"
    )
    assert db.reserve_job("q", "q:0", parse_duration)["id"] == first
    assert db.reserve_job("q", "q:1", parse_duration)["id"] == second


def test_retry_deadline_and_running_final_attempt(monkeypatch, tmp_path):
    clock = {"now": 1000.0}
    monkeypatch.setattr("jobman.database.time.time", lambda: clock["now"])
    db = Database(tmp_path)
    register(db)
    job_id = db.create_submission("q", [entry("retry")], user="test")[0]
    reserved = db.reserve_job("q", "q:0", parse_duration)
    assert reserved["first_dispatched_at"] == 1000
    assert reserved["retry_deadline"] == 4600
    attempt = db.start_attempt(job_id, "q:0")
    clock["now"] = 1010
    assert db.finish_attempt(
        job_id, outcome="TASK_FAILED", detail="exit 1", worker_results={0: {}}, backoff_seconds=30
    ) == "RETRY_WAIT"
    assert db.jobs(job_id=job_id)[0]["next_attempt_at"] == 1040

    clock["now"] = 1040
    db.reserve_job("q", "q:0", parse_duration)
    db.start_attempt(job_id, "q:0")
    clock["now"] = 5000
    assert db.finish_attempt(
        job_id, outcome="SUCCEEDED", detail="ok", worker_results={0: {}}, backoff_seconds=30
    ) == "SUCCEEDED"


def test_failure_after_deadline_is_terminal_and_crash_recovery_requeues(tmp_path):
    db = Database(tmp_path)
    register(db)
    job_id = db.create_submission("q", [entry("crash")], user="test")[0]
    db.reserve_job("q", "q:0", parse_duration)
    db.start_attempt(job_id, "q:0")
    recovered = db.recover_active_jobs("q")
    assert [row["id"] for row in recovered] == [job_id]
    assert db.jobs(job_id=job_id)[0]["status"] == "RETRY_WAIT"
    assert db.attempts(job_id)[0]["outcome"] == "INFRA_ERROR"


def test_retrying_job_can_be_cancelled(tmp_path):
    db = Database(tmp_path)
    register(db)
    job_id = db.create_submission("q", [entry("cancel")], user="test")[0]
    assert db.cancel_job(job_id) == "CANCELLED"
    row = db.jobs(job_id=job_id)[0]
    assert row["status"] == "CANCELLED"
    assert row["last_error"] == "cancelled by user"


def test_clean_archives_only_terminal_jobs(tmp_path):
    db = Database(tmp_path)
    register(db)
    finished, active = db.create_submission(
        "q", [entry("finished"), entry("active")], user="test"
    )
    with db.transaction() as connection:
        connection.execute("UPDATE jobs SET status='SUCCEEDED' WHERE id=?", (finished,))

    assert db.archive_jobs([finished]) == [finished]
    assert [row["id"] for row in db.jobs(include_archived=False)] == [active]
    assert [row["id"] for row in db.jobs(include_archived=True)] == [finished, active]

    import pytest

    with pytest.raises(ValueError, match="non-terminal"):
        db.archive_jobs([active])


def test_bulk_clean_can_be_restricted_to_a_queue(tmp_path):
    db = Database(tmp_path)
    register(db)
    first, second = db.create_submission("q", [entry("first"), entry("second")], user="test")
    with db.transaction() as connection:
        connection.execute("UPDATE jobs SET status='FAILED' WHERE id=?", (first,))
    assert db.archive_jobs(None, queue_name="q") == [first]
    assert [row["id"] for row in db.jobs(include_archived=False)] == [second]


def test_preparing_is_an_active_reserved_state(tmp_path):
    db = Database(tmp_path)
    register(db)
    job_id = db.create_submission("q", [entry("prepare")], user="test")[0]
    db.reserve_job("q", "q:0", parse_duration)
    db.mark_job_preparing(job_id)
    assert db.jobs(job_id=job_id)[0]["status"] == "PREPARING"
    assert db.active_job_count("q") == 1
    db.start_attempt(job_id, "q:0")
    assert db.jobs(job_id=job_id)[0]["status"] == "RUNNING"


def test_controller_state_is_recorded_on_attempt_and_recovery(tmp_path):
    db = Database(tmp_path)
    register(db)
    controller_entry = entry("controller")
    controller_entry["task_json"] = json.dumps(
        {
            "retry_for": "1h",
            "controller": {
                "script": "controller.sh",
                "restart": "on-failure",
                "restart_delay": "1s",
            },
        }
    )
    job_id = db.create_submission("q", [controller_entry], user="test")[0]
    db.reserve_job("q", "q:0", parse_duration)
    attempt = db.start_attempt(job_id, "q:0")
    assert attempt["controller_status"] == "PENDING"

    db.update_controller(
        job_id,
        1,
        status="RUNNING",
        pid=123,
        restarts=2,
    )
    current = db.attempts(job_id)[0]
    assert current["controller_status"] == "RUNNING"
    assert current["controller_pid"] == 123
    assert current["controller_restarts"] == 2

    db.recover_active_jobs("q")
    recovered = db.attempts(job_id)[0]
    assert recovered["controller_status"] == "INTERRUPTED"
    assert recovered["controller_pid"] is None


def test_requeue_preserves_attempts_and_resets_retry_window(monkeypatch, tmp_path):
    clock = {"now": 1000.0}
    monkeypatch.setattr("jobman.database.time.time", lambda: clock["now"])
    db = Database(tmp_path)
    register(db)
    job_id = db.create_submission("q", [entry("retry-again")], user="test")[0]
    db.reserve_job("q", "q:0", parse_duration)
    db.start_attempt(job_id, "q:0")
    clock["now"] = 5000
    assert db.finish_attempt(
        job_id,
        outcome="TASK_FAILED",
        detail="old failure",
        worker_results={0: {}},
        backoff_seconds=30,
    ) == "FAILED"
    db.archive_jobs([job_id])

    assert db.requeue_job(job_id) == "QUEUED"
    row = db.jobs(job_id=job_id)[0]
    assert row["first_dispatched_at"] is None
    assert row["retry_deadline"] is None
    assert row["next_attempt_at"] is None
    assert row["current_resource"] is None
    assert row["attempt_count"] == 1
    assert row["archived_at"] is None
    assert "previous error: old failure" in row["last_error"]

    clock["now"] = 5001
    reserved = db.reserve_job("q", "q:0", parse_duration)
    assert reserved["first_dispatched_at"] == 5001
    assert reserved["retry_deadline"] == 8601
    attempt = db.start_attempt(job_id, "q:0")
    assert attempt["number"] == 2


def test_requeue_blocked_job_waits_for_requeued_dependency(tmp_path):
    db = Database(tmp_path)
    register(db)
    parent, child = db.create_submission(
        "q", [entry("parent"), entry("child", ["parent"])], user="test"
    )
    with db.transaction() as connection:
        connection.execute(
            "UPDATE jobs SET status='FAILED', last_error='parent failed' WHERE id=?",
            (parent,),
        )
    db.update_dependency_states("q")
    assert db.jobs(job_id=child)[0]["status"] == "BLOCKED"

    assert db.requeue_job(parent) == "QUEUED"
    assert db.requeue_job(child) == "WAITING"
    with db.transaction() as connection:
        connection.execute("UPDATE jobs SET status='SUCCEEDED' WHERE id=?", (parent,))
    db.update_dependency_states("q")
    assert db.jobs(job_id=child)[0]["status"] == "QUEUED"


@pytest.mark.parametrize("status", ["QUEUED", "SUCCEEDED", "RETRY_WAIT", "RUNNING"])
def test_requeue_rejects_non_requeueable_states(tmp_path, status):
    db = Database(tmp_path)
    register(db)
    job_id = db.create_submission("q", [entry(f"not-{status.lower()}")], user="test")[0]
    with db.transaction() as connection:
        connection.execute("UPDATE jobs SET status=? WHERE id=?", (status, job_id))
    with pytest.raises(ValueError, match=f"cannot requeue job .* from {status}"):
        db.requeue_job(job_id)
