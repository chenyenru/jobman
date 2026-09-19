import json
import time

from jobman.board import _resource_worker_observation, _worker_observation_rows
from jobman.board_observations import begin_worker_observation, publish_worker_observations


class Database:
    def __init__(self, root):
        self.root = root
        self.identity = {"tpu_name": "test-tpu", "zone": "us-east5-b", "accelerator": "v6e-8",
                         "project": "test-project", "generation": 1, "config_hash": "a", "queue_name": "q"}

    def resource_observation_identity(self, rid):
        return dict(self.identity) if rid == "q:0" else None


def resource(db):
    return dict(db.identity, resource_id="q:0", assignment_identity=db.identity)


def worker(index=0, seen=None):
    return dict(index=index, observed_at=time.time() if seen is None else seen,
                boot_id="boot", processes=[], device_pids=[], device_idle=True)


def read(db, now=None):
    now = time.time() if now is None else now
    rows, error = _worker_observation_rows(db, now=now)
    return _resource_worker_observation(resource(db), rows, error, now=now)


def test_existing_all_worker_probes_make_idle_without_cloud_or_workload_calls(tmp_path):
    db = Database(tmp_path)
    first = time.time() - 40
    identity = begin_worker_observation(db, resource(db), workers_expected=2, indexes=[0, 1])
    assert read(db)["state"] == "UNKNOWN"
    publish_worker_observations(db, "q:0", identity, workers_expected=2, workers=[worker(0, first)])
    assert read(db)["state"] == "UNKNOWN"
    publish_worker_observations(db, "q:0", identity, workers_expected=2, workers=[worker(1)])
    result = read(db)
    assert result["state"] == "IDLE"
    assert result["observed_at"] == first
    assert read(db, now=first + 121)["state"] == "UNKNOWN"


def test_probe_failure_immediately_removes_previous_idle_confidence(tmp_path):
    db = Database(tmp_path)
    publish_worker_observations(db, "q:0", db.identity, workers_expected=1, workers=[worker()])
    assert read(db)["state"] == "IDLE"
    begin_worker_observation(db, resource(db), workers_expected=1, indexes=[0])
    assert read(db)["state"] == "UNKNOWN"


def test_delayed_success_cannot_override_newer_interrupted_probe(tmp_path):
    db = Database(tmp_path)
    older = begin_worker_observation(db, resource(db), workers_expected=1, indexes=[0])
    delayed = worker()
    newer = begin_worker_observation(db, resource(db), workers_expected=1, indexes=[0])
    assert older != newer
    publish_worker_observations(db, "q:0", older, workers_expected=1, workers=[delayed])
    assert read(db)["state"] == "UNKNOWN"
    publish_worker_observations(db, "q:0", newer, workers_expected=1, workers=[worker()])
    assert read(db)["state"] == "IDLE"


def test_replaced_resource_rejects_previous_probe(tmp_path):
    db = Database(tmp_path)
    identity = begin_worker_observation(db, resource(db), workers_expected=1, indexes=[0])
    db.identity["generation"] = 2
    assert not publish_worker_observations(db, "q:0", identity, workers_expected=1, workers=[worker()])
    assert read(db)["state"] == "UNKNOWN"


def test_receipt_excludes_raw_process_commands_tokens_and_fields(tmp_path):
    db = Database(tmp_path)
    evidence = dict(worker(), processes=[{"pid": 123, "argv": "secret-command", "token": "secret-token"}],
                    environment={"KEY": "secret-env"}, device_pids=[123])
    publish_worker_observations(db, "q:0", db.identity, workers_expected=1, workers=[evidence])
    data = (tmp_path / "board-worker-observations.json").read_text()
    assert "secret" not in data
    assert read(db)["state"] == "ACTIVE"
    assert json.loads(data)["resources"][0]["workers"][0]["processes"] == [{"pid": 123}]


def test_receipt_retains_printable_absolute_executable_path(tmp_path):
    db = Database(tmp_path)
    evidence = dict(worker(), processes=[
        {"pid": 123, "executable": "/usr/bin/google_guest_agent",
         "systemd_units": ["google-guest-agent.service"], "argv": "secret"},
        {"pid": 124, "executable": "/usr/bin/agent (deleted)"},
        {"pid": 125, "executable": "/usr/bin/agent (deleted)"},
        {"pid": 126, "executable": "relative/agent"},
        {"pid": 127, "executable": "/usr/bin/agent\nforged"},
    ])
    publish_worker_observations(db, "q:0", db.identity, workers_expected=1, workers=[evidence])
    data = json.loads((tmp_path / "board-worker-observations.json").read_text())
    assert data["resources"][0]["workers"][0]["processes"] == [
        {"pid": 123, "executable": "/usr/bin/google_guest_agent",
         "systemd_units": ["google-guest-agent.service"]},
        {"pid": 124, "executable": "/usr/bin/agent (deleted)"},
        {"pid": 125, "executable": "/usr/bin/agent (deleted)"},
        {"pid": 126},
        {"pid": 127},
    ]


def test_unknown_device_proof_never_becomes_idle(tmp_path):
    db = Database(tmp_path)
    publish_worker_observations(db, "q:0", db.identity, workers_expected=1,
                                workers=[dict(worker(), device_pids=None)])
    assert read(db)["state"] == "UNKNOWN"


def test_safe_failure_reason_is_retained_without_raw_diagnostics(tmp_path):
    db = Database(tmp_path)
    publish_worker_observations(db, "q:0", db.identity, workers_expected=1,
        workers=[dict(worker(), error="secret-token in raw SSH output", error_code="SSH_TIMEOUT")])
    data = (tmp_path / "board-worker-observations.json").read_text()
    assert "secret-token" not in data
    assert "Worker SSH observation timed out." in read(db)["reason"]
    assert read(db)["state"] == "UNKNOWN"
