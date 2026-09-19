"""Activity cards distinguish known attempt outcomes from observation failures."""
import json

import pytest

from jobman.board import build_snapshot
from tests.test_board import NOW, registry
from tests.test_external import activity_fixture


def test_lost_attempt_keeps_terminal_outcome_after_assignment_moves(tmp_path):
    db, store, run, config, _ = activity_fixture(tmp_path)
    store.observe(run['run_id'], 'ABSENT', now=NOW + 600)
    store.observe(run['run_id'], 'ABSENT', now=NOW + 631)
    config.experiments[0].assigned_resource_ids = []
    activity = build_snapshot(db, config, now=NOW + 900)['experiments'][0]['activity']
    assert activity['state'] == 'WAITING'
    assert activity['label'] == 'Waiting for recovery'


@pytest.mark.parametrize('phase,label,last_state', [
    ('evaluation-process-running', 'Last seen active · stale', 'ACTIVE_PROCESS'),
    ('starting', 'Last seen preparing · stale', 'WAITING'),
])
def test_stale_observation_preserves_last_known_phase_without_claiming_current_work(tmp_path, phase, label, last_state):
    db, store, run, config, evidence = activity_fixture(tmp_path)
    evidence['phase'] = phase
    store.observe(run['run_id'], 'RUNNING', detail=json.dumps(evidence), now=NOW + 20)
    snapshot = build_snapshot(db, config, now=NOW + 900)
    activity = snapshot['experiments'][0]['activity']
    assert activity['state'] == 'UNVERIFIED'
    assert activity['label'] == label
    assert activity['last_known_state'] == last_state
    assert activity['observed_at'] == NOW + 20
    assert activity['assigned_work_active'] is None
    assert snapshot['resources'][0]['availability']['state'] == 'UNKNOWN'
    assert snapshot['resources'][0]['availability']['can_assign'] is False


def test_failed_observation_has_distinct_label_and_preserves_last_success_time(tmp_path):
    db, store, run, config, _ = activity_fixture(tmp_path)
    store.observe(run['run_id'], 'UNKNOWN', detail=json.dumps({'observation_error': 'Worker SSH timed out.'}), now=NOW + 40)
    activity = build_snapshot(db, config, now=NOW + 50)['experiments'][0]['activity']
    assert activity['state'] == 'UNVERIFIED'
    assert activity['label'] == 'Workload check failed'
    assert activity['reason'] == 'Worker SSH timed out.'
    assert activity['observed_at'] == NOW + 20


def test_assignment_mismatch_has_distinct_label(tmp_path):
    db, _, _, config, _ = activity_fixture(tmp_path)
    config.experiments[0].assigned_resource_ids = []
    activity = build_snapshot(db, config, now=NOW + 30)['experiments'][0]['activity']
    assert activity['state'] == 'UNVERIFIED'
    assert activity['label'] == 'Assignment mismatch'


@pytest.mark.parametrize('manifest', ['board-resource-assignments.json', 'auto-resource-assignments.json'])
@pytest.mark.parametrize('valid_identity', [True, False])
def test_activity_uses_identity_bound_durable_assignment(tmp_path, valid_identity, manifest):
    db, _, _, config, _ = activity_fixture(tmp_path)
    config.experiments[0].assigned_resource_ids = []
    identity = db.resource_observation_identity('q:0')
    if not valid_identity:
        identity['generation'] += 1
    (db.root / manifest).write_text(json.dumps({
        'q:0': {'experiment_id': 'experiment', 'identity': identity, 'observed_at': NOW + 10}}))
    snapshot = build_snapshot(db, config, now=NOW + 30)
    experiment = snapshot['experiments'][0]
    assert experiment['activity']['state'] == ('ACTIVE_PROCESS' if valid_identity else 'UNVERIFIED')
    assert bool(experiment['assigned_resources']) is valid_identity
    assert config.experiments[0].assigned_resource_ids == []


def test_routing_away_does_not_credit_old_claim_to_original_experiment(tmp_path):
    db, _, _, config, _ = activity_fixture(tmp_path)
    other = registry().experiments[0].model_copy(update={'id': 'other'})
    config.experiments.append(other)
    (db.root / 'board-resource-assignments.json').write_text(json.dumps({
        'q:0': {'experiment_id': 'other', 'identity': db.resource_observation_identity('q:0'), 'observed_at': NOW + 10}}))
    snapshot = build_snapshot(db, config, now=NOW + 30)
    assert snapshot['experiments'][0]['activity']['label'] == 'Assignment mismatch'
    assert snapshot['experiments'][0]['assigned_resources'] == []
    assert snapshot['resources'][0]['reservation']['kind'] == 'EXTERNAL_RUN'
    assert snapshot['resources'][0]['availability']['can_assign'] is False


def test_current_canonical_attempt_takes_precedence_over_historical_seed_zero(tmp_path):
    db, store, run, config, evidence = activity_fixture(tmp_path)
    store.observe(run['run_id'], 'ABSENT', now=NOW + 600)
    store.observe(run['run_id'], 'ABSENT', now=NOW + 631)
    db.register_experiment_shards('experiment', ['fresh-canonical'])
    current = store.claim('experiment', 'fresh-canonical', 'q:0', now=NOW + 640)
    evidence['run_id'] = current['run_id']
    store.observe(current['run_id'], 'RUNNING', detail=json.dumps(evidence), now=NOW + 650)
    experiment = build_snapshot(db, config, now=NOW + 660)['experiments'][0]
    assert experiment['activity']['state'] == 'ACTIVE_PROCESS'
    assert experiment['activity']['observed_at'] == NOW + 650
    assert experiment['external_run_id'] == current['run_id']


@pytest.mark.parametrize('case', ['same_boot', 'changed_boot', 'changed_total', 'wrong_identity'])
def test_independent_observer_progress_is_opt_in_and_identity_bound(tmp_path, monkeypatch, case):
    from jobman.board_activity import publish_workload_observation
    db, store, run, config, evidence = activity_fixture(tmp_path)
    monkeypatch.setattr('jobman.board_activity.time.time', lambda: NOW + 300)
    identity = db.resource_observation_identity('q:0')
    for offset, count in [(200, 8), (240, 16)]:
        worker = {'index': 0, 'boot_id': 'boot-a', 'observed_at': NOW + offset}
        if case == 'changed_boot' and offset == 240:
            worker['boot_id'] = 'boot-b'
        detail = dict(evidence, observation_time=NOW + offset, assigned_work_active=True,
                      progress={'completed': count, 'total': 4000 if case == 'changed_total' and offset == 240 else 3840},
                      progress_observed_at=NOW + offset, workers=[worker])
        assert publish_workload_observation(db, store.rows()[0], identity,
            state='RUNNING', detail=detail, observed_at=NOW + offset)
    if case == 'wrong_identity':
        path = db.root / 'board-workload-observations.json'
        payload = json.loads(path.read_text())
        payload['runs'][0]['resource_identity']['generation'] += 1
        path.write_text(json.dumps(payload))
    # Scheduler consumers retain the expired persisted observation.
    default = build_snapshot(db, config, now=NOW + 310)
    assert default['experiments'][0]['activity']['state'] == 'UNVERIFIED'
    display = build_snapshot(db, config, now=NOW + 310, include_workload_observations=True)
    activity = display['experiments'][0]['activity']
    expected = 'PROGRESSING' if case == 'same_boot' else 'UNVERIFIED' if case == 'wrong_identity' else 'ACTIVE_PROCESS'
    assert activity['state'] == expected
    assert activity['progress_delta'] == (8 if case == 'same_boot' else None)
    assert store.rows()[0]['observed_at'] == NOW + 20


@pytest.mark.parametrize('phase,state,label', [
    ('no-matching-workload-process', 'WAITING', 'No workload process observed'),
    ('generation-process-not-observed', 'WAITING', 'No workload process observed'),
    ('generation-complete', 'WAITING', 'Generation finished · finalization pending'),
    ('evaluation-complete-awaiting-controller', 'WAITING', 'Evaluation finished · finalization pending'),
    ('FAILED', 'UNVERIFIED', 'Workload reported failure'),
])
def test_successful_independent_absence_check_reports_workload_outcome(tmp_path, monkeypatch, phase, state, label):
    from jobman.board_activity import publish_workload_observation
    db, store, run, config, _ = activity_fixture(tmp_path)
    monkeypatch.setattr('jobman.board_activity.time.time', lambda: NOW + 300)
    detail = {'phase': phase, 'processes': [], 'assigned_work_active': False,
              'observation_error': 'Fresh worker checks found no process matching this workload claim; scheduler ownership is preserved.',
              'runtime_failure': 'Runtime exited with status 1.' if phase == 'FAILED' else None}
    assert publish_workload_observation(db, store.rows()[0], db.resource_observation_identity('q:0'),
        state='UNKNOWN', detail=detail, observed_at=NOW + 300)
    snapshot = build_snapshot(db, config, now=NOW + 310, include_workload_observations=True)
    activity = snapshot['experiments'][0]['activity']
    assert activity['state'] == state
    assert activity['label'] == label
    assert activity['observed_at'] == NOW + 300
    if phase == 'FAILED':
        assert 'Runtime exited with status 1.' in activity['reason']
    resource = snapshot['resources'][0]
    assert resource['reservation']['kind'] == 'EXTERNAL_RUN'
    assert resource['availability']['state'] == 'UNKNOWN'
    assert resource['availability']['can_assign'] is False
    assert store.rows()[0]['state'] == 'RUNNING'
    assert store.rows()[0]['observed_at'] == NOW + 20


@pytest.mark.parametrize('case', ['stale', 'collector_error', 'process_present', 'missing_process_list', 'device_owned', 'native'])
def test_absence_display_requires_successful_fresh_independent_empty_process_check(tmp_path, monkeypatch, case):
    from jobman.board_activity import publish_workload_observation
    db, store, run, config, _ = activity_fixture(tmp_path)
    monkeypatch.setattr('jobman.board_activity.time.time', lambda: NOW + 300)
    detail = {'phase': 'no-matching-workload-process', 'processes': [], 'assigned_work_active': False}
    if case == 'process_present':
        detail['processes'] = [{'pid': 123, 'kind': 'evaluator'}]
    if case == 'missing_process_list':
        detail.pop('processes')
    if case == 'device_owned':
        detail['assigned_work_active'] = True
    if case == 'native':
        store.observe(run['run_id'], 'UNKNOWN', detail=json.dumps(detail), now=NOW + 300)
    else:
        assert publish_workload_observation(db, store.rows()[0], db.resource_observation_identity('q:0'),
            state='UNKNOWN', detail=detail, observed_at=NOW + 300,
            error='Worker SSH timed out.' if case == 'collector_error' else None)
    now = NOW + (430 if case == 'stale' else 310)
    snapshot = build_snapshot(db, config, now=now, include_workload_observations=True)
    activity = snapshot['experiments'][0]['activity']
    assert activity['state'] == 'UNVERIFIED'
    assert activity['label'] == 'Workload check failed'
    assert snapshot['resources'][0]['availability']['can_assign'] is False
