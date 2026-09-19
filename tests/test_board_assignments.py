import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from jobman.board import BoardRegistry
from jobman.board_assignments import AssignmentService, read_requests
from jobman.board_server import make_handler
from jobman.database import Database


def fixture():
    registry = BoardRegistry.model_validate({'experiments': [{'id': 'train', 'title': 'Training',
        'task_kind': 'training', 'compatible_accelerators': ['v6e-8'], 'allowed_regions': ['us-east5']}]})
    snapshot = {'experiments': [{'experiment_id': 'train', 'lifecycle': 'ACTIVE'}],
        'resources': [{'resource_id': 'r:0', 'tpu_name': 'node', 'generation': 1,
                       'region': 'us-east5', 'accelerator': 'v6e-8',
                       'cloud_freshness': 'fresh', 'verified_idle': True}]}
    return registry, snapshot


def test_preview_apply_durable_and_single_use(tmp_path):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    preview = service.preview([{'resource_id': 'r:0', 'experiment_id': 'train'}], registry, snapshot)
    assert preview['can_apply']
    result = service.apply(preview['preview_token'], registry, snapshot)
    assert result['request']['status'] == 'PENDING'
    assert read_requests(tmp_path)['requests'] == [result['request']]
    with pytest.raises(ValueError, match='already applied'):
        service.apply(preview['preview_token'], registry, snapshot)


@pytest.mark.parametrize('change', [
    {'external_run_id': 'owned'},
    {'region': 'us-central1'}, {'accelerator': 'v5p-128'}, {'job_id': 'running'}])
def test_blocked_resources(tmp_path, change):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    snapshot['resources'][0].update(change)
    preview = service.preview([{'resource_id': 'r:0', 'experiment_id': 'train'}], registry, snapshot)
    assert not preview['can_apply']
    with pytest.raises(ValueError):
        service.apply(preview['preview_token'], registry, snapshot)


def test_changed_identity_completed_and_duplicate(tmp_path):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    rows = [{'resource_id': 'r:0', 'experiment_id': 'train'}]
    preview = service.preview(rows, registry, snapshot)
    snapshot['resources'][0]['generation'] = 2
    with pytest.raises(ValueError, match='changed'):
        service.apply(preview['preview_token'], registry, snapshot)
    snapshot['experiments'][0]['lifecycle'] = 'COMPLETED'
    assert not service.preview(rows, registry, snapshot)['can_apply']
    with pytest.raises(ValueError, match='unique'):
        service.preview(rows * 2, registry, snapshot)


def test_stale_capacity_hold_can_queue_intent_only(tmp_path):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    snapshot['resources'][0].update(job_id='hold', verified_idle=False, cloud_freshness='stale',
        reservation={'kind': 'CAPACITY_HOLD', 'confirmed': True, 'job_id': 'hold'})
    snapshot['capacity_requests'] = [{'job_id': 'hold'}]
    preview = service.preview([{'resource_id': 'r:0', 'experiment_id': 'train'}], registry, snapshot)
    assert preview['can_apply'] and len(preview['rows'][0]['warnings']) == 2
    assert service.apply(preview['preview_token'], registry, snapshot)['request']['status'] == 'PENDING'


def test_expiry_registry_change_and_pending_conflict(tmp_path):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    rows = [{'resource_id': 'r:0', 'experiment_id': 'train'}]
    token = service.preview(rows, registry, snapshot)['preview_token']
    service.previews[token]['expires_at'] = 0
    with pytest.raises(ValueError, match='expired'):
        service.apply(token, registry, snapshot)
    token = service.preview(rows, registry, snapshot)['preview_token']
    registry.experiments[0].title = 'Changed'
    with pytest.raises(ValueError, match='changed'):
        service.apply(token, registry, snapshot)
    service.apply(service.preview(rows, registry, snapshot)['preview_token'], registry, snapshot)
    with pytest.raises(ValueError, match='pending'):
        service.apply(service.preview(rows, registry, snapshot)['preview_token'], registry, snapshot)


def test_training_bulk_pending_intent_and_inference_bulk_allowed(tmp_path):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    snapshot['resources'].append({**snapshot['resources'][0], 'resource_id': 'r:1', 'tpu_name': 'node2'})
    rows = [{'resource_id': rid, 'experiment_id': 'train'} for rid in ['r:0', 'r:1']]
    preview = service.preview(rows, registry, snapshot)
    assert preview['can_apply']
    assert service.apply(preview['preview_token'], registry, snapshot)['request']['status'] == 'PENDING'
    registry.experiments[0].task_kind = 'inference'
    assert service.preview(rows, registry, snapshot)['can_apply']


@pytest.mark.parametrize('state', ['LAUNCHING', 'RUNNING', 'UNKNOWN'])
def test_training_active_elsewhere_blocks_preview(tmp_path, state):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    snapshot['experiments'][0]['external_runs'] = [{'state': state, 'resource_id': 'elsewhere'}]
    rows = [{'resource_id': 'r:0', 'experiment_id': 'train'}]
    preview = service.preview(rows, registry, snapshot)
    assert not preview['can_apply']
    assert any('already has' in reason for reason in preview['rows'][0]['blocked_reasons'])
    registry.experiments[0].task_kind = 'inference'
    assert service.preview(rows, registry, snapshot)['can_apply']


def test_http_write_protection(tmp_path):
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(Database(tmp_path), BoardRegistry()))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = 'http://127.0.0.1:' + str(server.server_port)
    try:
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + '/api/assignments', headers={'Host': 'evil.invalid'}))
        assert error.value.code == 403
        with urlopen(base + '/api/assignments') as response:
            token = json.load(response)['csrf_token']
        for extra, expected in [({}, 403), ({'Origin': 'https://evil.invalid', 'X-CSRF-Token': token}, 403),
                                ({'Origin': base, 'X-CSRF-Token': token, 'Content-Type': 'text/plain'}, 415),
                                ({'Origin': base, 'X-CSRF-Token': token, 'Content-Type': 'application/json'}, 400)]:
            request = Request(base + '/api/assignments/preview', data=b'{}', headers=extra)
            with pytest.raises(HTTPError) as error:
                urlopen(request)
            assert error.value.code == expected
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize('reservation', [
    {'kind': 'WORKLOAD', 'confirmed': True},
    {'kind': 'UNKNOWN', 'confirmed': False},
    {'kind': 'CAPACITY_HOLD', 'confirmed': False},
    {'kind': 'EXTERNAL_RUN', 'confirmed': True},
])
def test_capacity_presentation_group_does_not_override_workload_ownership(tmp_path, reservation):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    snapshot['resources'][0].update(job_id='training-job', reservation={**reservation, 'job_id': 'training-job'})
    # Provisioning jobs and task-name heuristics both appear in this display group.
    snapshot['capacity_requests'] = [{'job_id': 'training-job'}]
    preview = service.preview([{'resource_id': 'r:0', 'experiment_id': 'train'}], registry, snapshot)
    assert not preview['can_apply']
    assert any('owner' in reason for reason in preview['rows'][0]['blocked_reasons'])


def test_legacy_capacity_group_needs_explicit_job_role(tmp_path):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    registry.experiments[0].task_kind = 'inference'
    snapshot['resources'][0]['job_id'] = 'hold'
    snapshot['capacity_requests'] = [{'job_id': 'hold'}]
    assignments = [{'resource_id': 'r:0', 'experiment_id': 'train'}]
    assert not service.preview(assignments, registry, snapshot)['can_apply']
    snapshot['experiments'][0]['jobs'] = [{'job_id': 'hold', 'role': 'CAPACITY_REQUEST', 'status': 'RUNNING'}]
    assert service.preview(assignments, registry, snapshot)['can_apply']
    snapshot['resources'][0]['reservation'] = {'kind': 'UNKNOWN', 'confirmed': False, 'job_id': 'hold'}
    assert not service.preview(assignments, registry, snapshot)['can_apply']


def test_conflicting_explicit_role_fences_even_a_confirmed_capacity_label(tmp_path):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    registry.experiments[0].task_kind = 'inference'
    snapshot['resources'][0].update(job_id='owner', reservation={
        'kind': 'CAPACITY_HOLD', 'confirmed': True, 'job_id': 'owner'})
    snapshot['experiments'][0]['jobs'] = [{'job_id': 'owner', 'role': 'WORKLOAD', 'status': 'RUNNING'}]
    assert not service.preview([{'resource_id': 'r:0', 'experiment_id': 'train'}], registry, snapshot)['can_apply']


@pytest.mark.parametrize('status', ['WAITING', 'QUEUED', 'PROVISIONING', 'PREPARING', 'RUNNING', 'RETRY_WAIT', 'UNKNOWN'])
def test_unfinished_native_training_blocks_another_assignment(tmp_path, status):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    snapshot['experiments'][0]['jobs'] = [{'job_id': 'native-job', 'role': 'WORKLOAD', 'status': status}]
    preview = service.preview([{'resource_id': 'r:0', 'experiment_id': 'train'}], registry, snapshot)
    assert not preview['can_apply']
    assert any('native job' in reason for reason in preview['rows'][0]['blocked_reasons'])


def test_primary_native_job_without_linked_jobs_is_still_fenced(tmp_path):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    snapshot['experiments'][0].update(job_id='native-job', jobman_status='RUNNING')
    assert not service.preview([{'resource_id': 'r:0', 'experiment_id': 'train'}], registry, snapshot)['can_apply']


def test_completed_native_job_and_capacity_request_do_not_count_as_training(tmp_path):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    snapshot['experiments'][0]['jobs'] = [
        {'job_id': 'old', 'role': 'WORKLOAD', 'status': 'SUCCEEDED'},
        {'job_id': 'capacity', 'role': 'CAPACITY_REQUEST', 'status': 'RUNNING'}]
    assert service.preview([{'resource_id': 'r:0', 'experiment_id': 'train'}], registry, snapshot)['can_apply']


def test_inferred_training_kind_enforces_job_and_batch_limits(tmp_path):
    service = AssignmentService(tmp_path)
    registry, snapshot = fixture()
    registry.experiments[0].task_kind = None
    snapshot['experiments'][0]['task_kind'] = 'training'
    assert service.choices(registry, snapshot)[0]['task_kind'] == 'training'
    snapshot['resources'].append({**snapshot['resources'][0], 'resource_id': 'r:1'})
    assignments = [{'resource_id': rid, 'experiment_id': 'train'} for rid in ('r:0', 'r:1')]
    assert service.preview(assignments, registry, snapshot)['can_apply']
    snapshot['experiments'][0]['external_runs'] = [{'state': 'UNKNOWN', 'resource_id': 'elsewhere'}]
    assert not service.preview(assignments[:1], registry, snapshot)['can_apply']
    snapshot['experiments'][0]['external_runs'] = []
    snapshot['experiments'][0]['jobs'] = [{'job_id': 'native', 'status': 'RETRY_WAIT', 'role': 'WORKLOAD'}]
    assert not service.preview(assignments[:1], registry, snapshot)['can_apply']


def test_separate_pending_requests_allowed_without_active_training(tmp_path):
    registry, snapshot = fixture()
    registry.experiments[0].task_kind = None
    snapshot['experiments'][0]['task_kind'] = 'training'
    snapshot['resources'].append({**snapshot['resources'][0], 'resource_id': 'r:1'})
    service = AssignmentService(tmp_path)
    other_service = AssignmentService(tmp_path)
    first = service.preview([{'resource_id': 'r:0', 'experiment_id': 'train'}], registry, snapshot)
    second = other_service.preview([{'resource_id': 'r:1', 'experiment_id': 'train'}], registry, snapshot)
    service.apply(first['preview_token'], registry, snapshot)
    other_service.apply(second['preview_token'], registry, snapshot)
    assert len(read_requests(tmp_path)['requests']) == 2


def test_bulk_training_alternatives_are_independent_pending_requests(tmp_path):
    registry, snapshot = fixture()
    snapshot['resources'].append({**snapshot['resources'][0], 'resource_id': 'r:1'})
    service = AssignmentService(tmp_path)
    rows = [{'resource_id': rid, 'experiment_id': 'train'} for rid in ('r:0', 'r:1')]
    result = service.apply(service.preview(rows, registry, snapshot)['preview_token'], registry, snapshot)
    assert len(result['requests']) == 2
    assert len({r['request_id'] for r in result['requests']}) == 2
    assert all(r['status'] == 'PENDING' and len(r['assignments']) == 1 for r in read_requests(tmp_path)['requests'])
