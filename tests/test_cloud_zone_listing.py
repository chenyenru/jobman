import json
import subprocess
from types import SimpleNamespace

from jobman.cloud import CloudRuntime


def runtime(responses, calls, zone="us-east5-b"):
    rt = CloudRuntime.__new__(CloudRuntime)
    rt.config = SimpleNamespace(tpu=SimpleNamespace(project="p", zone=zone))

    def run(command, **_kwargs):
        calls.append(command)
        kind = "describe" if "describe" in command else command[3]
        code, out = responses[kind] if kind in responses else responses["describe"]
        return subprocess.CompletedProcess(command, code, out, "boom" if code else "")

    rt._run = run
    return rt


LISTED = {
    "tpu-vm": (0, json.dumps([{"name": "projects/p/locations/z/nodes/a", "state": "READY"}])),
    "queued-resources": (0, json.dumps([
        {"name": "projects/p/locations/z/queuedResources/a", "state": {"state": "ACTIVE"}},
        {"name": "projects/p/locations/z/queuedResources/b", "state": {"state": "WAITING_FOR_RESOURCES"}}])),
}


def test_listing_states_and_absent_names(tmp_path):
    calls = []
    rt = runtime(LISTED, calls)
    assert rt.listed_resource_states("a", tmp_path) == ("READY", "ACTIVE")
    assert rt.listed_resource_states("b", tmp_path) == ("NOT_FOUND", "WAITING_FOR_RESOURCES")
    assert rt.listed_resource_states("gone", tmp_path) == ("NOT_FOUND", "NOT_FOUND")
    assert len(calls) == 2 and all(c[4] == "list" for c in calls)


def test_cache_is_shared_across_runtimes_in_same_zone_only(tmp_path):
    calls = []
    runtime(LISTED, calls).listed_resource_states("a", tmp_path)
    runtime(LISTED, calls).listed_resource_states("b", tmp_path)
    assert len(calls) == 2
    runtime(LISTED, calls, zone="europe-west4-a").listed_resource_states("a", tmp_path)
    assert len(calls) == 4


def test_stale_cache_is_refreshed(tmp_path):
    calls = []
    rt = runtime(LISTED, calls)
    rt.listed_resource_states("a", tmp_path)
    rt.listed_resource_states("a", tmp_path, max_age=0)
    assert len(calls) == 4


def test_failed_listing_falls_back_to_exact_describe(tmp_path):
    calls = []
    rt = runtime({"tpu-vm": (1, ""), "queued-resources": LISTED["queued-resources"],
                  "describe": (0, "READY\n")}, calls)
    assert rt.listed_resource_states("a", tmp_path) == ("READY", "READY")
    assert any("describe" in c for c in calls)
    # The failure is cached briefly: the next caller falls back without re-listing.
    assert json.loads((tmp_path / "p_us-east5-b.json").read_text())["error"]
    lists = sum("list" in c for c in calls)
    assert rt.listed_resource_states("a", tmp_path) == ("READY", "READY")
    assert sum("list" in c for c in calls) == lists
