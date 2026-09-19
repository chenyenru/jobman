from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from threading import Thread
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from jobman.board import BoardRegistry, build_snapshot
from jobman.board_inspection import MAX_LOG_BYTES, capture_worker_inspection, inspect_resource, sanitize_log
from jobman.board_server import make_handler
from jobman.config import parse_duration
from tests.test_board import NOW, make_database, registry
from tests.test_database import entry
from tests.test_external import setup


def external_inspection(tmp_path, *, kind="shared-shard-worker", **fields):
    database, store, run = setup(tmp_path)
    config = registry()
    config.experiments[0].assigned_resource_ids = ["q:0"]
    detail = {"run_id": run["run_id"], "run_kind": kind, "phase": "inference-running",
              "observation_time": NOW + 10, "assigned_work_active": True,
              "progress": {"completed": 16, "total": 3840},
              "processes": [{"pid": 42, "kind": "evaluator", "command": "secret command"}], **fields}
    store.observe(run["run_id"], "RUNNING", detail=json.dumps(detail), now=NOW + 10)
    return database, run, build_snapshot(database, config, now=NOW + 20)


def test_inspection_uses_exact_local_logs_and_preserves_observation_age(tmp_path, monkeypatch):
    database, run, snapshot = external_inspection(tmp_path)
    log = database.root / "shared-inference-controller" / "runs" / run["run_id"] / "0" / "worker.log"
    log.parent.mkdir(parents=True)
    log.write_text("earlier\n" * 5000 + "step=16\nwandb: https://wandb.ai/team/training/runs/abc123\n")
    os.utime(log, (NOW + 11, NOW + 11))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Inspection must not contact cloud or workers"))
    monkeypatch.setattr(Path, "glob", lambda *a, **kw: pytest.fail("Do not discover logs"))
    monkeypatch.setattr(Path, "iterdir", lambda *a, **kw: pytest.fail("Do not scan directories"))
    result = inspect_resource(database, snapshot, "q:0", now=NOW + 40)
    captured = [item for item in result["logs"] if item["available"]]
    assert len(captured) == 1
    assert captured[0]["truncated"]
    assert len(captured[0]["text"]) <= MAX_LOG_BYTES
    assert "step=16" in captured[0]["text"]
    assert captured[0]["observed_at"] == NOW + 11
    assert result["runs"][0]["progress"]["completed"] == 16
    assert result["runs"][0]["observed_at"] == NOW + 10
    assert result["wandb_urls"] == ["https://wandb.ai/team/training/runs/abc123"]
    assert result["runs"][0]["processes"] == [{"pid": 42, "worker_index": None, "kind": "evaluator"}]
    assert "claim_token" not in json.dumps(result)
    assert "secret command" not in json.dumps(result)


@pytest.mark.parametrize("kind", ["file", "parent", "fifo"])
def test_inspection_rejects_symlinks_and_special_files(tmp_path, kind):
    database, run, snapshot = external_inspection(tmp_path)
    base = database.root / "shared-inference-controller" / "runs" / run["run_id"]
    base.mkdir(parents=True)
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "worker.log").write_text("private sentinel")
    if kind == "parent":
        (base / "0").symlink_to(outside, target_is_directory=True)
    else:
        (base / "0").mkdir()
        if kind == "file":
            (base / "0" / "worker.log").symlink_to(outside / "worker.log")
        else:
            os.mkfifo(base / "0" / "worker.log")
    result = inspect_resource(database, snapshot, "q:0", now=NOW + 30)
    assert "private sentinel" not in json.dumps(result)
    assert not any(item["available"] for item in result["logs"])


def test_replaced_tpu_never_inherits_old_run_logs(tmp_path):
    database, run, snapshot = external_inspection(tmp_path, log_tail="previous TPU log")
    snapshot["resources"][0]["tpu_name"] = "replacement"
    result = inspect_resource(database, snapshot, "q:0", now=NOW + 30)
    assert result["runs"] == []
    assert result["logs"] == []


def test_wrong_embedded_run_identity_is_rejected(tmp_path):
    database, run, snapshot = external_inspection(tmp_path, run_id="wrong", log_tail="wrong run")
    result = inspect_resource(database, snapshot, "q:0", now=NOW + 30)
    assert result["runs"] == []


def test_external_logs_are_redacted_and_wandb_links_are_allowlisted(tmp_path):
    database, run, snapshot = external_inspection(tmp_path,
        log_tail="step=3\nWANDB_API_KEY=super-secret\nAuthorization: Bearer credential\nhf_abcdefghijk\n",
        wandb_urls=["https://wandb.ai/team/project/runs/a1?token=secret",
                    "https://wandb.ai.evil.invalid/team/project/runs/a1",
                    "javascript:alert(1)", "https://wandb.ai/team/project/runs/a1/../../evil"],
        workers=[{"index": 2, "wandb": {"entity": "team", "project": "project", "run_id": "b2"},
                  "log_tail": "training step=5"}])
    result = inspect_resource(database, snapshot, "q:0", now=NOW + 30)
    encoded = json.dumps(result)
    for secret in ("super-secret", "Bearer credential", "hf_abcdefghijk", "token=secret", "evil.invalid", "javascript:"):
        assert secret not in encoded
    assert result["wandb_urls"] == ["https://wandb.ai/team/project/runs/a1", "https://wandb.ai/team/project/runs/b2"]
    assert any(item["worker"] == 2 and item["text"] == "training step=5" for item in result["logs"])


def test_sft_launch_receipt_links_require_matching_claim(tmp_path):
    database, run, snapshot = external_inspection(tmp_path, kind="sft-training")
    path = database.root / "sft-recovery" / "runs" / run["run_id"] / "launch-receipt.json"
    path.parent.mkdir(parents=True)
    receipt = {"accepted": True, "claim_token": "wrong", "wandb": {"entity": "team", "project": "sft"}}
    path.write_text(json.dumps(receipt))
    assert not inspect_resource(database, snapshot, "q:0", now=NOW + 30)["wandb_urls"]
    receipt["claim_token"] = run["claim_token"]
    path.write_text(json.dumps(receipt))
    assert inspect_resource(database, snapshot, "q:0", now=NOW + 30)["wandb_urls"] == [
        f"https://wandb.ai/team/sft/runs/{run['run_id']}"]


def test_producer_capture_drops_credentials_and_commands():
    capture = capture_worker_inspection([{"index": 0, "observed_at": NOW,
        "claim_token": "secret", "environment": {"KEY": "private"},
        "processes": [{"pid": 3, "kind": "trainer", "cmdline": "private"}],
        "log_tail": "optimizer=20\nAPI_KEY=private",
        "wandb": {"entity": "team", "project": "sft", "run_id": "run1", "api_key": "private"}}])
    assert "private" not in json.dumps(capture)
    assert "secret" not in json.dumps(capture)
    assert capture[0]["wandb_urls"] == ["https://wandb.ai/team/sft/runs/run1"]
    assert "optimizer=20" in capture[0]["log_tail"]
    assert "private key" in sanitize_log("-----BEGIN PRIVATE KEY-----\nprivate-material\n-----END PRIVATE KEY-----")


def test_native_job_attempt_logs_and_heartbeat_progress(tmp_path):
    database = make_database(tmp_path)
    job_id = database.create_submission("q", [entry("train")], user="test")[0]
    database.reserve_job("q", "q:0", parse_duration)
    attempt = database.start_attempt(job_id, "q:0")
    log = Path(attempt["log_dir"]) / "worker-0.log"
    log.write_text("optimizer_step=7")
    seen = attempt["started_at"] + 5
    database.record_workload_heartbeat("experiment", job_id=job_id, phase="training",
                                       completed_units=7, total_units=20, observed_at=seen)
    snapshot = build_snapshot(database, registry(), now=seen + 2)
    result = inspect_resource(database, snapshot, "q:0", now=seen + 2)
    native = next(run for run in result["runs"] if run["run_id"] == job_id)
    assert native["progress"]["completed"] == 7
    assert native["phase"] == "training"
    assert any(log["text"] == "optimizer_step=7" for log in result["logs"])


def test_inspection_http_errors_and_host_protection(tmp_path):
    database = make_database(tmp_path)
    path = tmp_path / "registry.yaml"
    path.write_text("version: 1\n")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(database, path))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/resources/q%3A0/inspect", timeout=2) as response:
            assert json.load(response)["resource"]["resource_id"] == "q:0"
        with pytest.raises(HTTPError) as error:
            urlopen(base + "/api/resources/..%2Fprivate/inspect", timeout=2)
        assert error.value.code == 404
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + "/api/resources/q%3A0/inspect", headers={"Host": "evil.invalid"}), timeout=2)
        assert error.value.code == 403
        path.write_text("version: invalid\n")
        for endpoint in ("/api/snapshot", "/api/resources/q%3A0/inspect", "/api/assignments"):
            with pytest.raises(HTTPError) as error:
                urlopen(base + endpoint, timeout=2)
            assert error.value.code == 503
            assert "configuration is unavailable" in json.load(error.value)["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_refresh_requires_csrf_and_is_a_single_explicit_probe(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    database = make_database(tmp_path)
    calls = []
    module = ModuleType('jobman.board_probe')
    def probe(db, resource):
        calls.append(resource['resource_id'])
        return {'resource_id': resource['resource_id'], 'workers_observed': 8, 'error': None}
    module.probe_resource = probe
    monkeypatch.setitem(sys.modules, 'jobman.board_probe', module)
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(database, BoardRegistry()))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        with urlopen(base + '/api/assignments', timeout=2) as response:
            csrf = json.load(response)['csrf_token']
        endpoint = base + '/api/resources/q%3A0/refresh'
        headers = {'Origin': base, 'Content-Type': 'application/json', 'X-CSRF-Token': csrf}
        for changed in ({'Origin': 'https://evil.invalid'}, {'X-CSRF-Token': 'wrong'}, {'Sec-Fetch-Site': 'cross-site'}):
            with pytest.raises(HTTPError) as error:
                urlopen(Request(endpoint, data=b'{}', headers={**headers, **changed}), timeout=2)
            assert error.value.code == 403
        assert calls == []
        with urlopen(Request(endpoint, data=b'{}', headers=headers), timeout=2) as response:
            result = json.load(response)
        assert result['resource']['resource_id'] == 'q:0'
        assert result['verification']['workers_observed'] == 8
        assert calls == ['q:0']
        with pytest.raises(HTTPError) as error:
            urlopen(Request(endpoint, data=b'{}', headers=headers), timeout=2)
        assert error.value.code == 429
        with urlopen(base + '/api/resources/q%3A0/inspect', timeout=2) as response:
            assert 'verification' not in json.load(response)
        assert calls == ['q:0']
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + '/api/resources/missing/refresh', data=b'{}', headers=headers), timeout=2)
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_refresh_failure_is_actionable_and_releases_verification_lock(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    database = make_database(tmp_path)
    module = ModuleType('jobman.board_probe')
    calls = []
    def probe(db, resource):
        calls.append(resource['resource_id'])
        if len(calls) == 1:
            raise OSError('private filesystem detail')
        return {'resource_id': resource['resource_id'], 'error': 'worker did not respond'}
    module.probe_resource = probe
    monkeypatch.setitem(sys.modules, 'jobman.board_probe', module)
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(database, BoardRegistry()))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        with urlopen(base + '/api/assignments', timeout=2) as response:
            csrf = json.load(response)['csrf_token']
        request = Request(base + '/api/resources/q%3A0/refresh', data=b'{}', headers={
            'Origin': base, 'Content-Type': 'application/json', 'X-CSRF-Token': csrf})
        with pytest.raises(HTTPError) as error:
            urlopen(request, timeout=2)
        assert error.value.code == 503
        assert 'private filesystem detail' not in json.dumps(json.load(error.value))
        with urlopen(request, timeout=2) as response:
            assert json.load(response)['verification']['error'] == 'worker did not respond'
        assert len(calls) == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_uncertain_observation_keeps_exact_local_attempt_logs(tmp_path):
    database, run, snapshot = external_inspection(tmp_path)
    log = database.root / 'shared-inference-controller' / 'runs' / run['run_id'] / '0' / 'worker.log'
    log.parent.mkdir(parents=True)
    log.write_text('Last captured progress: 16')
    snapshot['experiments'][0]['external_runs'][0]['detail'] = 'Worker SSH unavailable'
    snapshot['experiments'][0]['external_runs'][0]['state'] = 'UNKNOWN'
    result = inspect_resource(database, snapshot, 'q:0', now=NOW + 30)
    assert any(item['text'] == 'Last captured progress: 16' for item in result['logs'])


@pytest.mark.parametrize('text', ['--api-key private-value', 'password private-value',
                                  'access_token: private-value', 'WANDB_API_KEY=private-value'])
def test_log_credentials_in_flags_and_environment_are_redacted(text):
    assert 'private-value' not in sanitize_log(text)


def test_capacity_attempt_does_not_inherit_external_workload_activity(tmp_path):
    database = make_database(tmp_path)
    job_id = database.create_submission('q', [entry('hold')], user='test')[0]
    database.reserve_job('q', 'q:0', parse_duration)
    attempt = database.start_attempt(job_id, 'q:0')
    snapshot = build_snapshot(database, registry(), now=attempt['started_at'] + 1)
    resource = snapshot['resources'][0]
    resource['reservation'] = {'kind': 'CAPACITY_HOLD', 'confirmed': True}
    resource['workload_activity'] = {'state': 'PROGRESSING', 'label': 'External training is progressing',
                                   'observed_at': attempt['started_at']}
    result = inspect_resource(database, snapshot, 'q:0', now=attempt['started_at'] + 1)
    native = next(run for run in result['runs'] if run['run_id'] == job_id)
    assert native['kind'] == 'capacity_hold'
    assert native['progress'] is None
    assert native['activity']['state'] == 'WAITING'
    assert native['activity']['label'] == 'Capacity reservation'
