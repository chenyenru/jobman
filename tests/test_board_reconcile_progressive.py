import json
from threading import Event

from jobman.board import CloudObservation, reconcile
from jobman.database import Database


def database(tmp_path):
    db = Database(tmp_path)
    db.register_queue(name="q", config_path="/q.yaml", config_hash="a", config_json=json.dumps({
        "tpu": {"project": "test", "zone": "us-east5-b", "accelerator": "v6e-8"}}))
    db.ensure_resources("q", 2, user="test")
    return db


def test_fast_resource_is_published_while_another_probe_is_still_pending(tmp_path, monkeypatch):
    db = database(tmp_path)
    recorded = Event()
    original = db.record_resource_observations

    def publish(rows):
        accepted = original(rows)
        if db.resource_observations().get("q:0"):
            recorded.set()
        return accepted

    monkeypatch.setattr(db, "record_resource_observations", publish)
    slow_name = db.resource("q:1")["tpu_name"]

    class Probe:
        def observe(self, **kwargs):
            if kwargs["name"] == slow_name:
                if not recorded.wait(3):
                    raise RuntimeError("Fast observation was withheld behind the slow probe")
                assert db.resource_observations()["q:0"]["observed_at"] == 100
            return CloudObservation("READY", "ACTIVE", 100)

    rows = reconcile(db, probe=Probe(), max_workers=2)
    assert all(row["error"] is None for row in rows)
    assert set(db.resource_observations()) == {"q:0", "q:1"}


def test_failed_refresh_keeps_previous_identity_bound_state_and_original_time(tmp_path):
    db = database(tmp_path)
    db.record_resource_observation("q:0", vm_state="READY", queued_resource_state="ACTIVE",
        observed_at=100, expected_identity=db.resource_observation_identity("q:0"))

    class Probe:
        def observe(self, **kwargs):
            raise RuntimeError("describe unavailable")

    rows = reconcile(db, probe=Probe(), now=200, max_workers=2)
    retained = db.resource_observations()["q:0"]
    assert retained["observed_at"] == 100
    assert retained["vm_state"] == "READY"
    assert retained["error"] == "describe unavailable"
    assert next(row for row in rows if row["resource_id"] == "q:0")["observed_at"] == 100
    assert db.resource_observations()["q:1"]["vm_state"] == "UNKNOWN"
