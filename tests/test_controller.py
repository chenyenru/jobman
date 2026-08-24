import json
import logging
import threading

from jobman.config import parse_duration
from jobman.controller import ControllerWorkload
from jobman.database import Database


def _running_attempt(tmp_path, controller):
    db = Database(tmp_path / "state")
    db.register_queue(name="q", config_path="/q", config_json="{}", config_hash="x")
    db.ensure_resources("q", 1, user="test")
    task = {"retry_for": "1h", "controller": controller}
    job_id = db.create_submission(
        "q",
        [
            {
                "submission_id": "task",
                "task_name": "task",
                "task_json": json.dumps(task),
                "snapshot_dir": str(tmp_path / "snapshot"),
                "needs": [],
            }
        ],
        user="test",
    )[0]
    db.reserve_job("q", "q:0", parse_duration)
    attempt = db.start_attempt(job_id, "q:0")
    return db, job_id, attempt, task


def test_controller_restarts_failure_then_preserves_success(tmp_path):
    controller = {
        "script": "controller.sh",
        "args": [],
        "restart": "on-failure",
        "restart_delay": "0s",
        "max_restarts": 1,
    }
    db, job_id, attempt, task = _running_attempt(tmp_path, controller)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "controller.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "count_file=$JOBMAN_SNAPSHOT_DIR/count\n"
        "count=0\n"
        "[ ! -f \"$count_file\" ] || count=$(cat \"$count_file\")\n"
        "echo $((count + 1)) > \"$count_file\"\n"
        "echo run=$count tpu=$TPU_NAME\n"
        "[ \"$count\" -ge 1 ]\n"
    )
    stop = threading.Event()
    environment = {
        "PATH": "/usr/bin:/bin",
        "JOBMAN_SNAPSHOT_DIR": str(snapshot),
        "TPU_NAME": "test-tpu",
    }
    workload = ControllerWorkload(
        database=db,
        job_id=job_id,
        attempt=attempt["number"],
        task=task,
        snapshot_dir=snapshot,
        log_dir=attempt["log_dir"],
        environment=environment,
        stop_event=stop,
        logger=logging.getLogger("test.controller"),
        poll_interval=0.01,
        terminate_timeout=0.2,
    )

    workload.run()

    state = db.attempts(job_id)[0]
    assert state["controller_status"] == "SUCCEEDED"
    assert state["controller_restarts"] == 1
    assert state["controller_exit_code"] == 0
    log = (tmp_path / "state/jobs" / job_id / "attempts/0001/controller.log").read_text()
    assert "run=0 tpu=test-tpu" in log
    assert "run=1 tpu=test-tpu" in log


def test_controller_failure_does_not_finish_remote_attempt(tmp_path):
    controller = {
        "script": "controller.sh",
        "args": [],
        "restart": "never",
        "restart_delay": "0s",
        "max_restarts": None,
    }
    db, job_id, attempt, task = _running_attempt(tmp_path, controller)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "controller.sh").write_text("exit 17\n")
    workload = ControllerWorkload(
        database=db,
        job_id=job_id,
        attempt=attempt["number"],
        task=task,
        snapshot_dir=snapshot,
        log_dir=attempt["log_dir"],
        environment={"PATH": "/usr/bin:/bin"},
        stop_event=threading.Event(),
        logger=logging.getLogger("test.controller"),
        poll_interval=0.01,
    )

    workload.run()

    state = db.attempts(job_id)[0]
    assert state["controller_status"] == "FAILED"
    assert state["controller_exit_code"] == 17
    assert db.jobs(job_id=job_id)[0]["status"] == "RUNNING"
