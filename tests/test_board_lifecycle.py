"""Completion API uses temporary state and never operates cloud resources."""
import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from jobman.board import build_snapshot
from jobman.board_assignments import read_requests, write_requests
from jobman.board_lifecycle import complete_experiment
from jobman.board_server import make_handler
from tests.test_board import make_database, registry, NOW
from tests.test_external import setup


def test_completion_is_durable_idempotent_and_preserves_measured_progress(tmp_path):
    db = make_database(tmp_path)
    config = registry()
    db.record_workload_heartbeat('experiment', job_id=None, phase='training',
                                completed_units=30, total_units=100, observed_at=NOW)
    first = complete_experiment(db, config, 'experiment')
    second = complete_experiment(db, config, 'experiment')
    assert first['lifecycle'] == 'COMPLETED'
    assert not first['already_completed'] and second['already_completed']
    assert first['completed_at'] == second['completed_at']
    assert db.experiment_states()['experiment']['lifecycle'] == 'COMPLETED'
    snapshot = build_snapshot(db, config, now=NOW + 1)
    assert snapshot['experiments'][0]['lifecycle'] == 'COMPLETED'
    assert db.latest_workload_heartbeats()['experiment']['completed_units'] == 30


def test_completion_preserves_existing_owner_and_prevents_new_claims(tmp_path):
    db, store, run = setup(tmp_path)
    before = store.rows()
    complete_experiment(db, registry(), 'experiment')
    assert store.rows() == before
    db.register_experiment_shards('experiment', ['next'])
    with pytest.raises(ValueError, match='ACTIVE experiment'):
        store.claim('experiment', 'next', 'q:0')
    assert db.resource('q:0')['tpu_name'] == run['tpu_name']


def test_completion_blocks_whole_pending_bulk_request_and_retry_is_safe(tmp_path):
    db = make_database(tmp_path)
    write_requests(tmp_path, dict(version=1, requests=[
        dict(request_id='mixed', status='PENDING', assignments=[
            dict(resource_id='q:0', experiment_id='experiment'), dict(resource_id='q:1', experiment_id='other')]),
        dict(request_id='other', status='PENDING', assignments=[dict(resource_id='q:2', experiment_id='other')])]))
    complete_experiment(db, registry(), 'experiment')
    requests = read_requests(tmp_path)['requests']
    assert [r['status'] for r in requests] == ['BLOCKED', 'PENDING']
    assert len(requests[0]['assignments']) == 2
    complete_experiment(db, registry(), 'experiment')
    assert read_requests(tmp_path)['requests'] == requests


@pytest.fixture
def server(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: pytest.fail('completion invoked cloud/worker operation'))
    db = make_database(tmp_path)
    config = registry()
    http = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(db, config))
    thread = Thread(target=http.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{http.server_port}'
    with urlopen(base+'/api/assignments') as response:
        token = json.load(response)['csrf_token']
    headers = {'Origin': base, 'Content-Type': 'application/json', 'X-CSRF-Token': token}
    try:
        yield db, base, headers
    finally:
        http.shutdown(); http.server_close(); thread.join()


def test_completion_http_action_updates_snapshot(server):
    db, base, headers = server
    path = base+'/api/experiments/experiment/complete'
    with urlopen(Request(path, data=b'{}', headers=headers)) as response:
        result = json.load(response)
    assert result['lifecycle'] == 'COMPLETED'
    with urlopen(base+'/api/snapshot') as response:
        assert json.load(response)['experiments'][0]['lifecycle'] == 'COMPLETED'
    with urlopen(Request(path, data=b'{}', headers=headers)) as response:
        assert json.load(response)['completed_at'] == result['completed_at']


@pytest.mark.parametrize('change,status', [({'Origin': 'http://evil.invalid'}, 403),
    ({'X-CSRF-Token': 'wrong'}, 403), ({'Host': 'evil.invalid'}, 403),
    ({'Sec-Fetch-Site': 'cross-site'}, 403), ({'Content-Type': 'text/plain'}, 415)])
def test_completion_rejects_untrusted_requests(server, change, status):
    db, base, headers = server
    with pytest.raises(HTTPError) as exc:
        urlopen(Request(base+'/api/experiments/experiment/complete', data=b'{}', headers={**headers, **change}))
    assert exc.value.code == status
    assert 'experiment' not in db.experiment_states()


@pytest.mark.parametrize('eid,body,status', [('missing', b'{}', 404),
    ('experiment', b'{"launch":true}', 400), ('experiment', b'[]', 400)])
def test_completion_rejects_unknown_experiments_and_payloads(server, eid, body, status):
    db, base, headers = server
    with pytest.raises(HTTPError) as exc:
        urlopen(Request(base+'/api/experiments/'+eid+'/complete', data=body, headers=headers))
    assert exc.value.code == status
    assert not db.experiment_states()
