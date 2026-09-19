"""Physical occupancy must remain separate from scheduler reservation state."""
import json
import subprocess

import pytest

from jobman.board import BoardRegistry, build_snapshot, freshness, recommend_placements
from jobman.external import ExternalRuns
from tests.test_board import NOW, FakeBucketProbe, FakeCloudProbe, create_job, make_database, registry


def worker_receipt(database, *, now=NOW, workers=8):
    return {
        'schema_version': 1, 'observed_at': now,
        'resources': [{
            'resource_id': 'q:0',
            'resource_identity': database.resource_observation_identity('q:0'),
            'observed_at': now, 'workers_expected': workers,
            'workers': [{'index': index, 'observed_at': now, 'boot_id': f'boot-{index}',
                         'processes': [], 'device_pids': [], 'device_idle': True}
                        for index in range(workers)],
        }],
    }


def write_receipt(database, payload=None):
    payload = worker_receipt(database) if payload is None else payload
    (database.root / 'board-worker-observations.json').write_text(json.dumps(payload))


def ready(database):
    database.update_resource('q:0', 'READY')
    database.record_resource_observation('q:0', vm_state='READY', queued_resource_state='ACTIVE', observed_at=NOW)


def test_positive_all_worker_idle_is_available_even_with_explicit_capacity_hold(tmp_path, monkeypatch):
    database = make_database(tmp_path)
    job_id = create_job(database, name='capacity-hold')
    database.reserve_job('q', 'q:0', lambda _: 3600)
    database.attach_experiment_job('experiment', job_id, role='CAPACITY_REQUEST')
    ready(database)
    write_receipt(database)
    config = registry()
    config.experiments[0].assigned_resource_ids = ['q:0']
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: pytest.fail('Snapshots must only read local receipts'))

    snapshot = build_snapshot(database, config, now=NOW)
    resource = snapshot['resources'][0]
    assert resource['reservation']['kind'] == 'CAPACITY_HOLD'
    assert resource['reservation']['confirmed'] is True
    assert resource['availability']['state'] == 'IDLE'
    assert resource['availability']['label'] == 'Idle · reserved'
    assert resource['availability']['can_assign'] is True
    assert resource['verified_idle'] is True
    assert resource['workload_activity']['state'] == 'WAITING'
    assert snapshot['fleet']['verified_idle'] == 1
    assert snapshot['fleet']['idle_reserved'] == 1
    assert snapshot['experiments'][0]['assigned_resources'][0]['availability'] == resource['availability']


@pytest.mark.parametrize('case', ['missing', 'stale', 'aging', 'partial', 'duplicate', 'future_worker',
                                 'future_receipt', 'later_than_receipt', 'wrong_identity', 'worker_error',
                                 'probe_error', 'no_boot', 'no_devices', 'no_positive_idle', 'invalid_bool_time',
                                 'duplicate_resource', 'malformed'])
def test_incomplete_or_uncertain_worker_observations_never_prove_idle(tmp_path, case):
    database = make_database(tmp_path)
    ready(database)
    payload = worker_receipt(database)
    row = payload['resources'][0]
    if case == 'stale': row['workers'][0]['observed_at'] = NOW - 601
    if case == 'aging': row['workers'][0]['observed_at'] = NOW - 120
    if case == 'partial': row['workers'].pop()
    if case == 'duplicate': row['workers'][0]['index'] = 1
    if case == 'future_worker': row['workers'][0]['observed_at'] = NOW + 1
    if case == 'future_receipt': payload['observed_at'] = NOW + 1
    if case == 'later_than_receipt': payload['observed_at'] = NOW - 1
    if case == 'wrong_identity': row['resource_identity']['generation'] += 1
    if case == 'worker_error': row['workers'][0]['error'] = 'SSH failed'
    if case == 'probe_error': row['error'] = 'SSH failed'
    if case == 'no_boot': row['workers'][0].pop('boot_id')
    if case == 'no_devices': row['workers'][0].pop('device_pids')
    if case == 'no_positive_idle': row['workers'][0].pop('device_idle')
    if case == 'invalid_bool_time': row['workers'][0]['observed_at'] = True
    if case == 'duplicate_resource': payload['resources'].append(dict(row))
    if case != 'missing': write_receipt(database, payload)
    if case == 'malformed': (database.root / 'board-worker-observations.json').write_text('{broken')

    resource = build_snapshot(database, BoardRegistry(), now=NOW)['resources'][0]
    assert resource['verified_idle'] is False
    assert resource['availability']['can_assign'] is False
    assert resource['availability']['state'] == 'UNKNOWN'
    assert resource['worker_observation']['reason']


def test_cloud_and_capacity_hold_alone_do_not_imply_busy_or_idle(tmp_path):
    database = make_database(tmp_path)
    job_id = create_job(database, name='capacity-hold')
    database.reserve_job('q', 'q:0', lambda _: 3600)
    database.attach_experiment_job('experiment', job_id, role='CAPACITY_REQUEST')
    ready(database)
    resource = build_snapshot(database, registry(), now=NOW)['resources'][0]
    assert resource['reservation']['kind'] == 'CAPACITY_HOLD'
    assert resource['availability']['state'] == 'UNKNOWN'
    assert resource['workload_activity']['state'] == 'UNVERIFIED'
    assert resource['verified_idle'] is False


@pytest.mark.parametrize('explicit_role', [None, 'WORKLOAD'])
def test_name_inferred_hold_or_workload_job_is_not_reassignment_authority(tmp_path, explicit_role):
    database = make_database(tmp_path)
    job_id = create_job(database, name='capacity-hold')
    database.reserve_job('q', 'q:0', lambda _: 3600)
    if explicit_role:
        database.attach_experiment_job('experiment', job_id, role=explicit_role)
    ready(database)
    write_receipt(database)
    resource = build_snapshot(database, registry(), now=NOW)['resources'][0]
    assert resource['availability']['state'] == 'IDLE'
    assert resource['availability']['can_assign'] is False
    assert resource['verified_idle'] is False
    assert resource['reservation']['kind'] == ('WORKLOAD' if explicit_role else 'CAPACITY_HOLD')


@pytest.mark.parametrize('state', ['LAUNCHING', 'RUNNING', 'UNKNOWN'])
def test_active_or_uncertain_external_claim_fences_even_positive_idle_workers(tmp_path, state):
    database = make_database(tmp_path)
    ready(database)
    database.register_experiment_shards('experiment', ['seed-0'], now=NOW - 1000)
    external = ExternalRuns(database)
    run = external.claim('experiment', 'seed-0', 'q:0', now=NOW - 900)
    if state != 'LAUNCHING':
        external.observe(run['claim_token'], state, detail='SSH failed' if state == 'UNKNOWN' else '{}', now=NOW - 800)
    write_receipt(database)
    resource = build_snapshot(database, registry(), now=NOW)['resources'][0]
    assert resource['worker_observation']['state'] == 'IDLE'
    assert resource['reservation']['kind'] == 'EXTERNAL_RUN'
    assert resource['availability']['state'] == 'UNKNOWN'
    assert resource['verified_idle'] is False
    assert 'claim' in resource['availability']['reason']


@pytest.mark.parametrize('busy_field', ['processes', 'device_pids'])
def test_actual_worker_occupancy_is_active_without_scheduler_job(tmp_path, busy_field):
    database = make_database(tmp_path)
    ready(database)
    payload = worker_receipt(database)
    payload['resources'][0]['workers'][0][busy_field] = [321]
    write_receipt(database, payload)
    snapshot = build_snapshot(database, BoardRegistry(), now=NOW)
    resource = snapshot['resources'][0]
    assert resource['reservation']['kind'] == 'NONE'
    assert resource['availability']['state'] == 'ACTIVE'
    assert resource['availability']['can_assign'] is False
    assert snapshot['fleet']['observed_active'] == 1


def test_new_receipt_cannot_refresh_old_worker_timestamps(tmp_path):
    database = make_database(tmp_path)
    ready(database)
    payload = worker_receipt(database, now=NOW - 601)
    payload['observed_at'] = NOW
    payload['resources'][0]['observed_at'] = NOW
    write_receipt(database, payload)
    resource = build_snapshot(database, BoardRegistry(), now=NOW)['resources'][0]
    assert resource['worker_observation']['freshness'] == 'stale'
    assert resource['worker_observation']['observed_at'] == NOW - 601
    assert resource['availability']['state'] == 'UNKNOWN'


def test_cloud_error_blocks_assignment_despite_idle_workers(tmp_path):
    database = make_database(tmp_path)
    ready(database)
    write_receipt(database)
    database.record_resource_observation('q:0', vm_state='READY', queued_resource_state='ACTIVE',
                                         observed_at=NOW, error='describe timed out')
    resource = build_snapshot(database, BoardRegistry(), now=NOW)['resources'][0]
    assert resource['availability']['state'] == 'UNKNOWN'
    assert resource['availability']['can_assign'] is False
    assert 'timed out' in resource['availability']['reason']


def test_positive_worker_evidence_allows_verified_warm_recommendation(tmp_path):
    database = make_database(tmp_path)
    ready(database)
    write_receipt(database)
    report = recommend_placements(database, registry(artifact_buckets={'us-east5': ['artifacts-us-east5']}),
                                  'experiment', cloud_probe=FakeCloudProbe('READY', 'ACTIVE'),
                                  bucket_probe=FakeBucketProbe(location='us-east5'), now=NOW)
    assert report['candidates'][0]['availability'] == 'VERIFIED_WARM'
    assert report['gcs_operations']['class_a'] == 0


@pytest.mark.parametrize('value', [True, False, float('nan'), float('inf'), 'now', NOW + 1, 0, None])
def test_invalid_or_future_timestamps_are_never_fresh(value):
    assert freshness(value, now=NOW) == 'unknown'
