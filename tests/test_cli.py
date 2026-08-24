import json

from click.testing import CliRunner

from jobman.cli import cli
from jobman.database import Database


def test_requeue_command_resets_job_and_warns_for_stopped_queue(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBMAN_STATE_DIR", str(tmp_path))
    database = Database()
    database.register_queue(
        name="q", config_path="/q.yaml", config_json="{}", config_hash="abc"
    )
    database.ensure_resources("q", 1, user="test")
    job_id = database.create_submission(
        "q",
        [
            {
                "submission_id": "failed",
                "task_name": "failed",
                "task_json": json.dumps({"retry_for": "1h"}),
                "snapshot_dir": "/snapshot/failed",
                "needs": [],
            }
        ],
        user="test",
    )[0]
    with database.transaction() as connection:
        connection.execute(
            "UPDATE jobs SET status='FAILED', last_error='boom' WHERE id=?", (job_id,)
        )

    result = CliRunner().invoke(cli, ["requeue", job_id])

    assert result.exit_code == 0
    assert f"{job_id}: QUEUED" in result.output
    assert "attempt history is preserved" in result.output
    assert "queue q is STOPPED" in result.output
    assert database.jobs(job_id=job_id)[0]["status"] == "QUEUED"


def test_requeue_command_reports_guard_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBMAN_STATE_DIR", str(tmp_path))
    database = Database()
    database.register_queue(
        name="q", config_path="/q.yaml", config_json="{}", config_hash="abc"
    )
    database.ensure_resources("q", 1, user="test")
    job_id = database.create_submission(
        "q",
        [
            {
                "submission_id": "queued",
                "task_name": "queued",
                "task_json": json.dumps({"retry_for": "1h"}),
                "snapshot_dir": "/snapshot/queued",
                "needs": [],
            }
        ],
        user="test",
    )[0]

    result = CliRunner().invoke(cli, ["requeue", job_id])

    assert result.exit_code != 0
    assert "cannot requeue" in result.output


def test_status_displays_controller_component_state(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBMAN_STATE_DIR", str(tmp_path))
    database = Database()
    database.register_queue(
        name="q", config_path="/q.yaml", config_json="{}", config_hash="abc"
    )
    database.ensure_resources("q", 1, user="test")
    job_id = database.create_submission(
        "q",
        [
            {
                "submission_id": "controller",
                "task_name": "controller",
                "task_json": json.dumps(
                    {
                        "retry_for": "1h",
                        "controller": {
                            "script": "controller.sh",
                            "restart": "on-failure",
                            "restart_delay": "1s",
                        },
                    }
                ),
                "snapshot_dir": "/snapshot/controller",
                "needs": [],
            }
        ],
        user="test",
    )[0]
    database.reserve_job("q", "q:0", lambda _value: 3600)
    database.start_attempt(job_id, "q:0")
    database.update_controller(
        job_id,
        1,
        status="RESTART_WAIT",
        pid=None,
        restarts=2,
        exit_code=1,
        error="boom",
    )

    result = CliRunner().invoke(cli, ["status", job_id])

    assert result.exit_code == 0
    assert "Jobs · 1 job · 0 correct · 1 running · 0 left · 1 queue" in result.output
    assert "q · 1 job · 0 correct · 1 running · 0 left" in result.output
    assert "States · 1 running" in result.output
    assert "CONTROLLER" in result.output
    assert "RESTART_WAIT(restarts=2)" in result.output


def test_status_progress_counts_partition_jobs(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBMAN_STATE_DIR", str(tmp_path))
    database = Database()
    database.register_queue(
        name="q", config_path="/q.yaml", config_json="{}", config_hash="abc"
    )
    database.ensure_resources("q", 1, user="test")
    entries = [
        {
            "submission_id": name,
            "task_name": name,
            "task_json": json.dumps({"retry_for": "1h"}),
            "snapshot_dir": f"/snapshot/{name}",
            "needs": [],
        }
        for name in ("correct", "running", "waiting", "failed")
    ]
    job_ids = database.create_submission("q", entries, user="test")
    with database.transaction() as connection:
        connection.execute("UPDATE jobs SET status='SUCCEEDED' WHERE id=?", (job_ids[0],))
        connection.execute("UPDATE jobs SET status='RUNNING' WHERE id=?", (job_ids[1],))
        connection.execute("UPDATE jobs SET status='WAITING' WHERE id=?", (job_ids[2],))
        connection.execute("UPDATE jobs SET status='FAILED' WHERE id=?", (job_ids[3],))

    result = CliRunner().invoke(cli, ["status"])

    assert result.exit_code == 0
    assert "Jobs · 4 jobs · 1 correct · 1 running · 2 left · 1 queue" in result.output
    assert "q · 4 jobs · 1 correct · 1 running · 2 left" in result.output
    assert "States · 1 running · 1 waiting · 1 succeeded · 1 failed" in result.output


def test_instance_lists_active_resource_and_assigned_job(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBMAN_STATE_DIR", str(tmp_path))
    database = Database()
    database.register_queue(
        name="q", config_path="/q.yaml", config_json="{}", config_hash="abc"
    )
    database.ensure_resources("q", 2, user="test")
    database.update_resource("q:1", "ERROR", error="stale failure")
    job_id = database.create_submission(
        "q",
        [
            {
                "submission_id": "work",
                "task_name": "work",
                "task_json": json.dumps({"retry_for": "1h"}),
                "snapshot_dir": "/snapshot/work",
                "needs": [],
            }
        ],
        user="test",
    )[0]
    database.reserve_job("q", "q:0", lambda _value: 3600)
    database.update_resource("q:0", "BUSY")
    database.start_attempt(job_id, "q:0")

    result = CliRunner().invoke(cli, ["instance"])

    assert result.exit_code == 0
    assert "TPU instances · 1 active" in result.output
    assert "test-jobman-q-1" in result.output
    assert "test-jobman-q-2" not in result.output
    assert "ERROR" not in result.output
    assert job_id in result.output
    assert "test-work" in result.output
    assert "BUSY" in result.output
    assert "RUNNING" in result.output

    all_result = CliRunner().invoke(cli, ["instance", "--all", "--queue", "q"])

    assert all_result.exit_code == 0
    assert "TPU instances · 2 resource slots" in all_result.output
    assert "test-jobman-q-1" in all_result.output
    assert "test-jobman-q-2" in all_result.output
    assert "ERROR" in all_result.output


def test_instance_rejects_unknown_queue(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBMAN_STATE_DIR", str(tmp_path))

    result = CliRunner().invoke(cli, ["instance", "--queue", "missing"])

    assert result.exit_code != 0
    assert "queue not found: missing" in result.output
