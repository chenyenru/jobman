"""Opt-in live acceptance test.

Run only with disposable queue/task files and explicit authorization:

    JOBMAN_LIVE_SMOKE=1 \
    JOBMAN_LIVE_QUEUE=/path/to/queue.yaml \
    JOBMAN_LIVE_TASK=/path/to/task.yaml \
    pytest -q tests/test_live_smoke.py
"""

import os
import time

import pytest

from jobman.config import load_queue
from jobman.database import Database
from jobman.service import stop_queue, submit


@pytest.mark.skipif(os.environ.get("JOBMAN_LIVE_SMOKE") != "1", reason="live TPU smoke is opt-in")
def test_submit_provision_mount_run_and_idle_cleanup():
    queue_path = os.environ["JOBMAN_LIVE_QUEUE"]
    task_path = os.environ["JOBMAN_LIVE_TASK"]
    timeout = int(os.environ.get("JOBMAN_LIVE_TIMEOUT", "7200"))
    database = Database()
    queue = load_queue(queue_path)
    job_id = submit(task_path, queue_path, database=database)[0]
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = database.jobs(job_id=job_id)[0]["status"]
        if status in {"SUCCEEDED", "FAILED", "BLOCKED", "CANCELLED"}:
            break
        time.sleep(10)
    else:
        pytest.fail(f"job {job_id} did not finish within {timeout}s")
    assert status == "SUCCEEDED"
    stop_queue(queue.config.name, database=database)
    deadline = time.time() + 300
    while time.time() < deadline:
        if all(resource["status"] == "ABSENT" for resource in database.resources(queue.config.name)):
            break
        time.sleep(5)
    assert all(resource["status"] == "ABSENT" for resource in database.resources(queue.config.name))
