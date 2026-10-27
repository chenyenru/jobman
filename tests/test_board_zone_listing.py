import json
import subprocess

from jobman.board import CloudProbe, _assert_board_command_is_class_a_free, reconcile
from tests.test_board_reconcile_progressive import database


def listing_runner(vms, qrs, *, fail=None):
    commands = []

    def runner(command, **_kwargs):
        commands.append(command)
        _assert_board_command_is_class_a_free(command)
        assert command[4] == "list" and "storage" not in command
        kind = command[3]
        if kind == fail:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="PERMISSION_DENIED")
        if kind == "tpu-vm":
            rows = [{"name": f"projects/p/locations/z/nodes/{n}", "state": s} for n, s in vms.items()]
        else:
            rows = [{"name": f"projects/p/locations/z/queuedResources/{n}", "state": {"state": s}}
                    for n, s in qrs.items()]
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(rows), stderr="")

    return runner, commands


def test_zone_listing_matches_describe_semantics():
    runner, commands = listing_runner({"a": "READY"}, {"a": "ACTIVE", "b": "WAITING_FOR_RESOURCES"})
    result = CloudProbe(runner).observe_zone(names=["a", "b", "gone"], zone="z", project="p", observed_at=5)
    assert len(commands) == 2
    assert (result["a"].vm_state, result["a"].queued_resource_state) == ("READY", "ACTIVE")
    assert (result["b"].vm_state, result["b"].queued_resource_state) == ("NOT_FOUND", "WAITING_FOR_RESOURCES")
    assert (result["gone"].vm_state, result["gone"].queued_resource_state) == ("NOT_FOUND", "NOT_FOUND")
    assert all(o.error is None and o.observed_at == 5 for o in result.values())


def test_failed_listing_is_unknown_never_not_found():
    runner, _ = listing_runner({}, {"a": "ACTIVE"}, fail="tpu-vm")
    result = CloudProbe(runner).observe_zone(names=["a"], zone="z", project="p")
    assert result["a"].vm_state == "UNKNOWN"
    assert result["a"].queued_resource_state == "ACTIVE"
    assert "PERMISSION_DENIED" in result["a"].error


def test_reconcile_uses_one_listing_pair_per_zone(tmp_path):
    db = database(tmp_path)
    live = db.resource("q:0")["tpu_name"]
    runner, commands = listing_runner({live: "READY"}, {live: "ACTIVE"})
    rows = reconcile(db, probe=CloudProbe(runner), now=100, max_workers=4)
    assert len(commands) == 2
    states = {row["resource_id"]: (row["vm_state"], row["queued_resource_state"]) for row in rows}
    assert states == {"q:0": ("READY", "ACTIVE"), "q:1": ("NOT_FOUND", "NOT_FOUND")}
    assert db.resource_observations()["q:1"]["vm_state"] == "NOT_FOUND"
