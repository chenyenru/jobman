import sqlite3

import pytest

from jobman.external import ExternalRuns
from jobman.board import build_snapshot
from tests.test_board import make_database, registry, NOW


def setup(tmp_path):
    db = make_database(tmp_path)
    db.register_experiment_shards('experiment', ['seed-0'])
    store = ExternalRuns(db)
    run = store.claim('experiment', 'seed-0', 'q:0', now=NOW)
    return db, store, run


def shared_fixture(tmp_path):
    import json
    db, store, run = setup(tmp_path)
    config = registry()
    config.experiments[0].assigned_resource_ids = ['q:0']
    evidence = {'run_id': run['run_id'], 'run_kind': 'shared-shard-worker',
                'phase': 'inference-running', 'progress': {'completed': 8, 'total': 3840},
                'progress_observed_at': NOW + 20, 'observation_time': NOW + 20,
                'processes': [{'pid': 40, 'kind': 'evaluator'}], 'assigned_work_active': True}
    store.observe(run['run_id'], 'RUNNING', detail=json.dumps(evidence), now=NOW + 20)
    db.record_workload_heartbeat('experiment', job_id=None, phase='evaluation-process-running',
                                completed_units=2000, total_units=3840, observed_at=NOW + 21)
    receipt = {'schema_version': 1, 'observed_at': NOW + 20,
               'experiments': {'experiment': {'completed': 800, 'total': 3840,
                   'done_chunks': 100, 'claimed_chunks': 2, 'pending_chunks': 378,
                   'sampling_schedule_version': 'shared-chunk-seed-v1', 'observed_at': NOW + 20}}}
    return db, config, receipt


def test_shared_unique_total_does_not_become_worker_progress(tmp_path):
    import json
    db, config, receipt = shared_fixture(tmp_path)
    (db.root / 'shared-inference-status.json').write_text(json.dumps(receipt))
    snapshot = build_snapshot(db, config, now=NOW + 22)
    experiment = snapshot['experiments'][0]
    assert experiment['progress']['completed'] == 800
    assert experiment['shard_details'][0]['role'] == 'shared-worker'
    assert experiment['shard_details'][0]['progress']['completed'] == 8
    assert experiment['activity']['state'] == 'ACTIVE_PROCESS'
    assert snapshot['resources'][0]['workload_activity']['progress_delta'] is None


def test_shared_stale_aggregate_keeps_original_timestamp_and_unverifies_activity(tmp_path):
    import json
    db, config, receipt = shared_fixture(tmp_path)
    (db.root / 'shared-inference-status.json').write_text(json.dumps(receipt))
    row = build_snapshot(db, config, now=NOW + 400)['experiments'][0]
    assert row['progress']['completed'] == 800
    assert row['progress']['observed_at'] == NOW + 20
    assert row['progress']['freshness'] == 'stale'
    assert row['activity']['state'] == 'UNVERIFIED'


@pytest.mark.parametrize('change', [
    {'completed': 4000}, {'completed': True}, {'total': 4000},
    {'done_chunks': 101}, {'pending_chunks': 0}, {'observed_at': NOW + 100},
    {'sampling_schedule_version': None},
])
def test_shared_invalid_aggregate_never_falls_back_to_old_full_run(tmp_path, change):
    import json
    db, config, receipt = shared_fixture(tmp_path)
    receipt['experiments']['experiment'].update(change)
    (db.root / 'shared-inference-status.json').write_text(json.dumps(receipt))
    row = build_snapshot(db, config, now=NOW + 22)['experiments'][0]
    assert row['progress'] is None
    assert row['activity']['state'] == 'UNVERIFIED'


def test_unknown_and_expired_freshness_never_release_work(tmp_path):
    db, store, run = setup(tmp_path)
    store.observe(run['run_id'], 'RUNNING', now=NOW+1)
    store.observe(run['run_id'], 'UNKNOWN', now=NOW+9000)
    assert db.experiment_shard_summary('experiment')['claimed'] == 1
    assert store.rows()[0]['observed_at'] == NOW+1
    assert db.expire_shard_claims('experiment', now=NOW+10000) == 0


def test_two_confirmed_losses_and_fencing(tmp_path):
    db, store, run = setup(tmp_path)
    store.observe(run['run_id'], 'ABSENT', now=NOW+601)
    assert store.rows()[0]['state'] == 'UNKNOWN'
    store.observe(run['run_id'], 'ABSENT', now=NOW+640)
    assert store.rows()[0]['state'] == 'LOST'
    replacement = store.claim('experiment', 'seed-0', 'q:0', now=NOW+641)
    with pytest.raises(ValueError, match='superseded'):
        store.observe(run['run_id'], 'SUCCEEDED', output_uri='/old', output_checksum='abc')
    assert replacement['run_id'] != run['run_id']


def test_unknown_breaks_consecutive_absence(tmp_path):
    _, store, run = setup(tmp_path)
    for state, seconds in [('ABSENT',601),('UNKNOWN',650),('ABSENT',700)]:
        store.observe(run['run_id'], state, now=NOW+seconds)
    assert store.rows()[0]['state'] == 'UNKNOWN'


def test_launch_grace_and_no_double_claim(tmp_path):
    _, store, run = setup(tmp_path)
    with pytest.raises(ValueError):
        store.claim('experiment','seed-0','q:0',now=NOW+1)
    store.observe(run['run_id'],'ABSENT',now=NOW+1)
    store.observe(run['run_id'],'ABSENT',now=NOW+50)
    assert store.rows()[0]['state'] == 'UNKNOWN'


def test_changed_resource_identity_cannot_be_claimed(tmp_path):
    db=make_database(tmp_path)
    db.register_experiment_shards('experiment',['seed-0'])
    with pytest.raises(ValueError,match='identity changed'):
        ExternalRuns(db).claim('experiment','seed-0','q:0',expected_tpu_name='old-name')
    assert db.experiment_shard_summary('experiment')['pending']==1


def test_recovery_resolves_replacement_without_rewriting_old_attempt(tmp_path):
    db, store, old_run = setup(tmp_path)
    old_identity = store.resolve_resources(['q:0'])['q:0']
    store.observe(old_run['run_id'], 'ABSENT', now=NOW+601)
    store.observe(old_run['run_id'], 'ABSENT', now=NOW+640)
    with db.transaction() as connection:
        connection.execute("UPDATE resources SET tpu_name='replacement', generation=generation+1 WHERE id='q:0'")
    targets = store.resolve_resources(['q:0', 'q:0', 'missing:0'])
    assert list(targets) == ['q:0']
    assert targets['q:0']['tpu_name'] == 'replacement'
    assert targets['q:0']['generation'] == old_identity['generation'] + 1
    with pytest.raises(ValueError, match='identity changed'):
        store.claim('experiment', 'seed-0', 'q:0', expected_identity=old_identity, now=NOW+641)
    run = store.claim('experiment', 'seed-0', 'q:0', expected_identity=targets['q:0'], now=NOW+642)
    assert run['tpu_name'] == 'replacement'
    assert next(r for r in store.rows() if r['run_id'] == old_run['run_id'])['tpu_name'] == old_run['tpu_name']


@pytest.mark.parametrize('mutation', [
    "UPDATE resources SET generation=generation+1 WHERE id='q:0'",
    "UPDATE queues SET config_hash='changed' WHERE name='q'",
])
def test_claim_rejects_changed_generation_or_config_even_with_same_vm_name(tmp_path, mutation):
    db = make_database(tmp_path)
    db.register_experiment_shards('experiment', ['seed-0'])
    store = ExternalRuns(db)
    identity = store.resolve_resources(['q:0'])['q:0']
    with db.transaction() as connection:
        connection.execute(mutation)
    with pytest.raises(ValueError, match='identity changed'):
        store.claim('experiment', 'seed-0', 'q:0', expected_identity=identity)
    assert store.rows() == []
    assert db.experiment_shard_summary('experiment')['pending'] == 1


def test_completion_requires_durable_evidence_and_records_provenance(tmp_path):
    db, store, run = setup(tmp_path)
    with pytest.raises(ValueError, match='durable'):
        store.observe(run['run_id'],'SUCCEEDED',now=NOW+2)
    store.observe(run['run_id'],'SUCCEEDED',output_uri='/durable/result.json',output_checksum='abc',now=NOW+2)
    shard = dict(db.experiment_shards('experiment')[0])
    assert shard['status'] == 'SUCCEEDED'
    assert shard['external_run_id'] == run['run_id']
    assert shard['tpu_name'] == run['tpu_name']


def test_board_external_identity_and_prediction_progress(tmp_path):
    db, store, run = setup(tmp_path)
    store.observe(run['run_id'],'RUNNING',now=NOW)
    db.record_workload_heartbeat('experiment',job_id=None,phase='evaluation-process-running',
                                completed_units=1168,total_units=3840,observed_at=NOW)
    row = build_snapshot(db, registry(), now=NOW)['experiments'][0]
    assert row['jobman_status'] == 'EXTERNAL_RUNNING'
    assert row['job_id'] is None
    assert row['resource_id'] == 'q:0'
    assert row['queue'] == 'q'
    assert row['progress'] == {'completed':1168,'total':3840,'unit':'predictions',
                              'observed_at':NOW,'freshness':'fresh'}
    row = build_snapshot(db, registry(), now=NOW+10000)['experiments'][0]
    assert row['jobman_status'] == 'EXTERNAL_UNVERIFIED'


@pytest.mark.parametrize('replica_state', ['RUNNING', 'UNKNOWN', 'LAUNCHING'])
def test_board_primary_identity_and_all_external_resource_fences(tmp_path,replica_state):
    db,store,canonical=setup(tmp_path)
    db.ensure_resources('q',2,user='test')
    for rid in ['q:0','q:1']:
        db.update_resource(rid,'READY')
        db.record_resource_observation(rid,vm_state='READY',queued_resource_state='ACTIVE',observed_at=NOW)
    store.observe(canonical['run_id'],'RUNNING',now=NOW)
    db.register_experiment_shards('experiment',['seed-0-v4-replica'])
    replica=store.claim('experiment','seed-0-v4-replica','q:1',now=NOW+1)
    if replica_state != 'LAUNCHING':
        store.observe(replica['run_id'],replica_state,now=NOW+2)
    db.record_workload_heartbeat('experiment',job_id=None,phase='evaluation-process-running',
                                completed_units=1168,total_units=3840,observed_at=NOW)
    config=registry()
    config.experiments[0].assigned_resource_ids=['q:0','q:1']
    snapshot=build_snapshot(db,config,now=NOW+3)
    row=snapshot['experiments'][0]
    assert row['external_run_id']==canonical['run_id']
    assert row['resource_id']=='q:0'
    assert row['jobman_status']=='EXTERNAL_RUNNING'
    assert row['lifecycle']=='ACTIVE'
    assert row['progress']['completed']==1168
    assert row['progress']['total']==3840
    assert [run['run_id'] for run in row['external_runs']]==[canonical['run_id'],replica['run_id']]
    expected={'q:0':canonical['run_id'],'q:1':replica['run_id']}
    for resources in [snapshot['resources'],row['assigned_resources']]:
        assert {r['resource_id']:r['external_run_id'] for r in resources}==expected
        assert all(not r['verified_idle'] for r in resources)
    assert snapshot['fleet']['verified_idle']==0


def test_board_without_canonical_uses_latest_external_attempt(tmp_path):
    db=make_database(tmp_path)
    db.register_experiment_shards('experiment',['geo3k-15epochs-seed0'])
    store=ExternalRuns(db)
    original=store.claim('experiment','geo3k-15epochs-seed0','q:0',now=NOW)
    store.observe(original['run_id'],'ABSENT',now=NOW+601)
    store.observe(original['run_id'],'ABSENT',now=NOW+640)
    replacement=store.claim('experiment','geo3k-15epochs-seed0','q:0',now=NOW+641)
    row=build_snapshot(db,registry(),now=NOW+642)['experiments'][0]
    assert row['external_run_id']==replacement['run_id']
    assert row['jobman_status']=='EXTERNAL_LAUNCHING'


def test_board_active_shared_worker_outranks_older_lost_seed_zero(tmp_path):
    db, store, canonical = setup(tmp_path)
    db.ensure_resources('q', 2, user='test')
    store.observe(canonical['run_id'], 'ABSENT', now=NOW + 601)
    store.observe(canonical['run_id'], 'ABSENT', now=NOW + 640)
    db.register_experiment_shards('experiment', ['shared-worker-a'])
    shared = store.claim('experiment', 'shared-worker-a', 'q:1', now=NOW + 641)
    store.observe(shared['run_id'], 'RUNNING', now=NOW + 642)

    row = build_snapshot(db, registry(), now=NOW + 643)['experiments'][0]
    assert row['external_run_id'] == shared['run_id']
    assert row['resource_id'] == 'q:1'
    assert row['jobman_status'] == 'EXTERNAL_RUNNING'

    stale = build_snapshot(db, registry(), now=NOW + 1243)['experiments'][0]
    assert stale['external_run_id'] == shared['run_id']
    assert stale['jobman_status'] == 'EXTERNAL_UNVERIFIED'


def activity_fixture(tmp_path):
    import json
    db,store,run=setup(tmp_path)
    config=registry()
    config.experiments[0].assigned_resource_ids=['q:0']
    config.experiments[0].title='OLMo3 posttraining8k AIME evaluation'
    evidence={'phase':'evaluation-process-running', 'run_id':run['run_id'],
              'processes':[{'pid':12,'start_ticks':'123','kind':'evaluator'}]}
    store.observe(run['run_id'],'RUNNING',detail=json.dumps(evidence),now=NOW+20)
    return db,store,run,config,evidence


@pytest.mark.parametrize('previous,current,expected', [(8,16,'PROGRESSING'),(16,16,'ACTIVE_PROCESS'),(16,8,'ACTIVE_PROCESS')])
def test_activity_requires_same_claim_counter_increase(tmp_path,previous,current,expected):
    db,store,run,config,_=activity_fixture(tmp_path)
    for offset,count in [(10,previous),(20,current)]:
        db.record_workload_heartbeat('experiment',job_id=None,phase='evaluation-process-running',
                                    completed_units=count,total_units=3840,observed_at=NOW+offset)
    snapshot=build_snapshot(db,config,now=NOW+30)
    experiment=snapshot['experiments'][0]
    assert experiment['task_kind']=='inference'
    assert experiment['activity']['state']==expected
    detail=experiment['shard_details'][0]
    assert detail['role']=='canonical'
    assert detail['progress']=={'completed':current,'total':3840,'unit':'predictions',
                                'observed_at':NOW+20,'freshness':'fresh'}
    for resource in [snapshot['resources'][0],experiment['assigned_resources'][0]]:
        assert resource['workload_activity']['state']==expected
        assert resource['workload_activity']['run_id']==run['run_id']
    assert experiment['activity']['progress_delta']==(8 if expected=='PROGRESSING' else None)


def test_unchanged_latest_counter_keeps_last_change_without_claiming_progress(tmp_path):
    db,_,_,config,_=activity_fixture(tmp_path)
    for offset,count in [(5,8),(10,16),(20,16)]:
        db.record_workload_heartbeat('experiment',job_id=None,phase='evaluation-process-running',
                                    completed_units=count,total_units=3840,observed_at=NOW+offset)
    activity=build_snapshot(db,config,now=NOW+30)['experiments'][0]['activity']
    assert activity['state']=='ACTIVE_PROCESS'
    assert activity['last_change_at']==NOW+10
    assert activity['progress_delta'] is None


@pytest.mark.parametrize('case', ['stale','future','unknown','wrong_tpu','unassigned','empty_processes',
                                 'wrong_detail_claim','stale_probe','future_probe'])
def test_activity_rejects_unverified_run_evidence(tmp_path,case):
    import json
    db,store,run,config,evidence=activity_fixture(tmp_path)
    for offset,count in [(10,8),(20,16)]:
        db.record_workload_heartbeat('experiment',job_id=None,phase='evaluation-process-running',
                                    completed_units=count,total_units=3840,observed_at=NOW+offset)
    now=NOW+30
    if case=='stale': now=NOW+1000
    if case=='future': store.observe(run['run_id'],'RUNNING',detail=json.dumps(evidence),now=NOW+100)
    if case=='unknown': store.observe(run['run_id'],'UNKNOWN',now=NOW+25)
    if case=='wrong_tpu':
        # Simulate a replacement slot while preserving the historical claim.
        original=db.instances
        def instances(**kwargs):
            return [{**dict(row),'tpu_name':'different-tpu'} for row in original(**kwargs)]
        db.instances=instances
    if case=='unassigned': config.experiments[0].assigned_resource_ids=[]
    if case=='empty_processes':
        evidence['processes']=[]
        store.observe(run['run_id'],'RUNNING',detail=json.dumps(evidence),now=NOW+20)
    if case=='wrong_detail_claim':
        evidence['run_id']='old-attempt'
        store.observe(run['run_id'],'RUNNING',detail=json.dumps(evidence),now=NOW+20)
    if case in {'stale_probe','future_probe'}:
        evidence['observation_time']=NOW-1000 if case=='stale_probe' else NOW+100
        store.observe(run['run_id'],'RUNNING',detail=json.dumps(evidence),now=NOW+20)
    assert build_snapshot(db,config,now=now)['experiments'][0]['activity']['state']=='UNVERIFIED'


@pytest.mark.parametrize('phase', ['model-download','external-launcher-active','preparing','restoring','training-validation'])
def test_bootstrap_is_not_inference_or_training_activity(tmp_path,phase):
    import json
    db,store,run,config,evidence=activity_fixture(tmp_path)
    evidence['phase']=phase
    evidence['assigned_work_active']=False
    store.observe(run['run_id'],'RUNNING',detail=json.dumps(evidence),now=NOW+20)
    for offset,count in [(10,8),(20,16)]:
        db.record_workload_heartbeat('experiment',job_id=None,phase=phase,
                                    completed_units=count,total_units=3840,observed_at=NOW+offset)
    activity=build_snapshot(db,config,now=NOW+30)['experiments'][0]['activity']
    assert activity['state']=='WAITING'
    assert activity['label']=='Preparing workload'


def test_progress_cannot_bridge_prior_claim_or_freshen_old_heartbeat(tmp_path):
    db,store,run,config,evidence=activity_fixture(tmp_path)
    db.record_workload_heartbeat('experiment',job_id=None,phase='evaluation-process-running',
                                completed_units=8,total_units=3840,observed_at=NOW-1)
    db.record_workload_heartbeat('experiment',job_id=None,phase='evaluation-process-running',
                                completed_units=16,total_units=3840,observed_at=NOW+10)
    assert build_snapshot(db,config,now=NOW+30)['experiments'][0]['activity']['state']=='ACTIVE_PROCESS'
    import json
    store.observe(run['run_id'],'RUNNING',detail=json.dumps(evidence),now=NOW+1000)
    detail=build_snapshot(db,config,now=NOW+1001)['experiments'][0]['shard_details'][0]
    assert detail['activity']['state']=='ACTIVE_PROCESS'
    assert detail['progress']['completed']==16
    assert detail['progress']['observed_at']==NOW+10
    assert detail['progress']['freshness']=='stale'


def test_explicit_old_heartbeat_claim_cannot_inflate_current_progress(tmp_path):
    db,store,run,config,_=activity_fixture(tmp_path)
    for offset,count in [(10,8),(20,16)]:
        db.record_workload_heartbeat('experiment',job_id=None,phase='evaluation-process-running',
                                    completed_units=count,total_units=3840,observed_at=NOW+offset,
                                    detail='External run '+('0'*32)+'; old observer still returning')
    row=build_snapshot(db,config,now=NOW+30)['experiments'][0]['shard_details'][0]
    assert row['progress']['completed'] is None
    assert row['activity']['state']=='ACTIVE_PROCESS'
    assert row['activity']['progress_delta'] is None


@pytest.mark.parametrize('detail', ['{bad','[]', '{"progress":42}', '{"progress":{"completed":true,"total":3840}}'])
def test_replica_malformed_progress_never_inherits_canonical_counts(tmp_path,detail):
    db,store,run,config,_=activity_fixture(tmp_path)
    db.ensure_resources('q',2,user='test')
    config.experiments[0].assigned_resource_ids.append('q:1')
    db.register_experiment_shards('experiment',['seed-0-v4-replica'])
    replica=store.claim('experiment','seed-0-v4-replica','q:1',now=NOW+1)
    store.observe(replica['run_id'],'RUNNING',detail=detail,now=NOW+20)
    db.record_workload_heartbeat('experiment',job_id=None,phase='evaluation-process-running',
                                completed_units=1704,total_units=3840,observed_at=NOW+20)
    experiment=build_snapshot(db,config,now=NOW+30)['experiments'][0]
    replicas=[row for row in experiment['shard_details'] if row['role']=='replica']
    assert replicas[0]['progress']['completed'] is None
    assert experiment['progress']['completed']==1704
    assert experiment['progress']['total']==3840
    assert experiment['activity']['state']=='ACTIVE_PROCESS'


def test_replica_progress_and_retention_are_separate_from_canonical(tmp_path):
    import json
    db,store,run,config,_=activity_fixture(tmp_path)
    db.ensure_resources('q',2,user='test')
    config.experiments[0].assigned_resource_ids.append('q:1')
    db.register_experiment_shards('experiment',['seed-0-v4-replica'])
    replica=store.claim('experiment','seed-0-v4-replica','q:1',now=NOW+1)
    evidence={'phase':'replica-running','processes':[{'pid':40}],
              'progress':{'completed':0,'total':3840},'retained_count':80,
              'progress_observed_at':NOW+18,'canonical_progress':False}
    store.observe(replica['run_id'],'RUNNING',detail=json.dumps(evidence),now=NOW+20)
    db.record_workload_heartbeat('experiment',job_id=None,phase='evaluation-process-running',
                                completed_units=1704,total_units=3840,observed_at=NOW+20)
    experiment=build_snapshot(db,config,now=NOW+30)['experiments'][0]
    replica_detail=next(row for row in experiment['shard_details'] if row['role']=='replica')
    assert replica_detail['progress']['completed'] is None
    assert replica_detail['retained_progress']=={'completed':80,'total':3840,'unit':'predictions'}
    assert replica_detail['activity']['state']=='ACTIVE_PROCESS'
    assert experiment['progress']['completed']==1704


def test_qwen_training_steps_and_durable_completion(tmp_path):
    import json
    db=make_database(tmp_path)
    config=registry()
    config.experiments[0].task_kind='training'
    config.experiments[0].assigned_resource_ids=['q:0']
    shard='geo3k-15epochs-seed0'
    db.register_experiment_shards('experiment',[shard])
    store=ExternalRuns(db)
    run=store.claim('experiment',shard,'q:0',now=NOW)
    evidence={'phase':'production','assigned_work_active':True,'workers_observed':8}
    store.observe(run['run_id'],'RUNNING',detail=json.dumps(evidence),now=NOW+20)
    for offset,count in [(10,11),(20,12)]:
        db.record_workload_heartbeat('experiment',job_id=None,phase='production',
                                    completed_units=count,total_units=248,observed_at=NOW+offset)
    experiment=build_snapshot(db,config,now=NOW+30)['experiments'][0]
    assert experiment['task_kind']=='training'
    assert experiment['activity']['state']=='PROGRESSING'
    assert experiment['shard_details'][0]['progress']['unit']=='optimizer_steps'
    assert experiment['shard_details'][0]['progress']['completed']==12
    store.observe(run['run_id'],'SUCCEEDED',output_uri='/checkpoint248',output_checksum='abc',now=NOW+40)
    db.set_experiment_lifecycle('experiment','COMPLETED',now=NOW+40)
    completed=build_snapshot(db,config,now=NOW+10000)['experiments'][0]
    assert completed['activity']['state']=='COMPLETED'
    assert completed['progress']['completed']==12  # No invented final counter from lifecycle alone.
    assert completed['progress']['label']=='Last observed'


@pytest.mark.parametrize('completed', [16,None])
def test_newer_structured_progress_supersedes_heartbeat_but_preserves_historical_counter(tmp_path,completed):
    import json
    db,store,run,config,evidence=activity_fixture(tmp_path)
    db.record_workload_heartbeat('experiment',job_id=None,phase='evaluation-process-running',
                                completed_units=8,total_units=3840,observed_at=NOW+10)
    evidence.update(progress={'completed':completed,'total':3840},progress_observed_at=NOW+20,
                    observation_time=NOW+20,assigned_work_active=True)
    store.observe(run['run_id'],'RUNNING',detail=json.dumps(evidence),now=NOW+21)
    row=build_snapshot(db,config,now=NOW+30)['experiments'][0]['shard_details'][0]
    assert row['progress']['completed']==(16 if completed is not None else 8)
    assert row['progress']['observed_at']==(NOW+20 if completed is not None else NOW+10)
    assert row['progress']['freshness']==('fresh' if completed is not None else 'stale')
    assert row['progress_source']==('external_detail' if completed is not None else 'historical_heartbeat')
    assert row['activity']['label']=='Assigned workload active'
    assert row['activity']['state']=='ACTIVE_PROCESS'


def test_process_without_device_ownership_is_not_assigned_work(tmp_path):
    import json
    db,store,run,config,evidence=activity_fixture(tmp_path)
    evidence['assigned_work_active']=False
    store.observe(run['run_id'],'RUNNING',detail=json.dumps(evidence),now=NOW+20)
    row=build_snapshot(db,config,now=NOW+30)['experiments'][0]
    assert row['activity']['state']=='ACTIVE_PROCESS'
    assert row['activity']['label'].startswith('Process present')
    assert row['activity']['assigned_work_active'] is False


@pytest.mark.parametrize('case', ['valid','old_event','wrong_delta','wrong_run','no_boot','future_event'])
def test_replica_progress_event_requires_correlated_recent_evidence(tmp_path,case):
    import json
    db,store,run,config,_=activity_fixture(tmp_path)
    db.ensure_resources('q',2,user='test')
    config.experiments[0].assigned_resource_ids.append('q:1')
    db.register_experiment_shards('experiment',['seed-0-v4-replica'])
    replica=store.claim('experiment','seed-0-v4-replica','q:1',now=NOW+1)
    evidence={'run_id':replica['run_id'],'boot_id':'boot-123','phase':'replica-running',
              'processes':[{'pid':40}],'assigned_work_active':True,
              'progress':{'completed':104,'total':3840},'progress_observed_at':NOW+25,
              'last_progress_change_at':NOW+20,'progress_delta':8,
              'previous_progress':{'completed':96,'total':3840,'observed_at':NOW+10}}
    now=NOW+30
    if case=='old_event':
        now=NOW+400
        evidence['progress_observed_at']=NOW+390
    if case=='wrong_delta': evidence['progress_delta']=16
    if case=='wrong_run': evidence['run_id']='0'*32
    if case=='no_boot': evidence['boot_id']=None
    if case=='future_event': evidence['last_progress_change_at']=NOW+50
    store.observe(replica['run_id'],'RUNNING',detail=json.dumps(evidence),now=now-1)
    experiment=build_snapshot(db,config,now=now)['experiments'][0]
    row=next(row for row in experiment['shard_details'] if row['role']=='replica')
    assert (row['activity']['state']=='PROGRESSING') == (case=='valid')
    if case=='valid':
        assert row['activity']['last_change_at']==NOW+20
        assert row['activity']['progress_delta']==8
        assert experiment['activity']['state']!='PROGRESSING'


def test_completed_experiment_without_shards_preserves_final_counter_time(tmp_path):
    db=make_database(tmp_path)
    db.record_workload_heartbeat('experiment',job_id=None,phase='completed',
                                completed_units=3840,total_units=3840,observed_at=NOW)
    db.set_experiment_lifecycle('experiment','COMPLETED',now=NOW+10)
    row=build_snapshot(db,registry(),now=NOW+10000)['experiments'][0]
    assert row['progress']['completed']==3840
    assert row['progress']['observed_at']==NOW
    assert row['progress']['label']=='Final result'
    assert row['progress']['freshness']=='final'
    assert row['activity']['state']=='COMPLETED'


def test_ready_capacity_and_pending_shard_do_not_prove_work(tmp_path):
    db=make_database(tmp_path)
    config=registry()
    config.experiments[0].assigned_resource_ids=['q:0']
    db.register_experiment_shards('experiment',['seed-0'])
    db.update_resource('q:0','READY')
    db.record_resource_observation('q:0',vm_state='READY',queued_resource_state='ACTIVE',observed_at=NOW)
    snapshot=build_snapshot(db,config,now=NOW)
    assert snapshot['experiments'][0]['activity']['state']=='WAITING'
    resource = snapshot['resources'][0]
    assert resource['workload_activity']['state'] == 'UNVERIFIED'
    assert resource['availability']['state'] == 'UNKNOWN'
    assert resource['verified_idle'] is False
    assert 'No worker/device observation' in resource['workload_activity']['reason']


def test_external_phase_does_not_inherit_old_training_heartbeat(tmp_path):
    import json
    db, store, run = setup(tmp_path)
    db.record_workload_heartbeat('experiment', job_id=None, phase='training',
        completed_units=30, observed_at=NOW - 1)
    store.observe(run['claim_token'], 'ABSENT', now=NOW + 1,
        detail=json.dumps({'run_id': run['run_id'], 'phase': 'absent',
                           'observation_time': NOW + 1}))
    row = build_snapshot(db, registry(), now=NOW + 2)['experiments'][0]
    assert row['phase'] == 'absent'
    assert row['jobman_status'] == 'EXTERNAL_UNKNOWN'
