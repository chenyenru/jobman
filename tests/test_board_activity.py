import json
import time
from copy import deepcopy

from jobman.board_activity import merge_workload_observations, publish_workload_observation


class Database:
    def __init__(self, root):
        self.root = root
        self.identity = {'tpu_name': 'test-tpu', 'zone': 'us-east5-b', 'accelerator': 'v6e-8',
                         'project': 'test-project', 'generation': 1, 'config_hash': 'a', 'queue_name': 'q'}

    def resource_observation_identity(self, rid):
        return dict(self.identity) if rid == 'q:0' else None


def run(now):
    return dict(run_id='run1', experiment_id='test', shard_id='seed0', resource_id='q:0',
                tpu_name='test-tpu', zone='us-east5-b', state='UNKNOWN', created_at=now-1000,
                observed_at=now-500, detail='old scheduler diagnostic')


def observation(seen, count=20, boot='boot1'):
    return dict(phase='training', assigned_work_active=True,
                progress={'completed':count,'total':100}, progress_observed_at=seen,
                processes=[{'pid':123,'kind':'trainer','argv':'secret-command','token':'secret-value'}],
                workers=[dict(index=0,observed_at=seen,boot_id=boot,device_pids=[123])])


def test_new_probe_updates_display_without_mutating_scheduler_record(tmp_path):
    db=Database(tmp_path); now=time.time(); original=run(now); before=deepcopy(original)
    assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(now),observed_at=now)
    displayed=merge_workload_observations(db,[original],now=now+1)[0]
    assert original == before
    assert displayed['state']=='RUNNING'
    assert displayed['observed_at']==now
    assert displayed['activity_observer']['source']=='independent-worker-observer'
    assert 'secret' not in (tmp_path/'board-workload-observations.json').read_text()


def test_source_time_survives_receipt_reads_and_age(tmp_path):
    db=Database(tmp_path); now=time.time(); original=run(now)
    seen=now-90
    assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(seen),observed_at=seen)
    displayed=merge_workload_observations(db,[original],now=now+1000)[0]
    assert displayed['observed_at']==seen
    assert json.loads(displayed['detail'])['progress_observed_at']==seen


def test_generation_change_and_terminal_runs_reject_old_activity(tmp_path):
    db=Database(tmp_path); now=time.time(); original=run(now)
    assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(now),observed_at=now)
    terminal=dict(original,state='LOST')
    assert merge_workload_observations(db,[terminal],now=now+1)==[terminal]
    db.identity['generation']=2
    assert merge_workload_observations(db,[original],now=now+1)==[original]


def test_late_probe_cannot_replace_newer_worker_or_scheduler_evidence(tmp_path):
    db=Database(tmp_path); now=time.time(); original=run(now)
    assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(now),observed_at=now)
    assert not publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(now-10),observed_at=now-10)
    updated=dict(original,observed_at=now+1,detail='newer scheduler observation')
    assert merge_workload_observations(db,[updated],now=now+2)==[updated]


def test_errors_do_not_keep_stale_active_flags_and_preserve_measured_counter(tmp_path):
    db=Database(tmp_path); now=time.time(); original=run(now)
    original['detail']=json.dumps(dict(observation(now-500),run_id=original['run_id'],observation_time=now-500))
    assert publish_workload_observation(db,original,db.identity,state='UNKNOWN',detail={},observed_at=None,error='SSH observation timed out')
    displayed=merge_workload_observations(db,[original],now=now+1)[0]
    detail=json.loads(displayed['detail'])
    assert displayed['state']=='UNKNOWN'
    assert detail['observation_time'] is None
    assert detail['observation_error']=='SSH observation timed out'
    assert detail.get('assigned_work_active') is not True
    assert detail['progress']['completed']==20
    assert detail['progress_observed_at']==now-500


def test_counter_delta_requires_same_worker_boot_and_counter_shape(tmp_path):
    db=Database(tmp_path); now=time.time(); original=run(now)
    for seen,count,boot in [(now-50,20,'boot1'),(now-30,25,'boot1')]:
        assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(seen,count,boot),observed_at=seen)
    detail=json.loads(merge_workload_observations(db,[original],now=now+1)[0]['detail'])
    assert detail['progress_delta']==5
    assert detail['previous_progress']==dict(completed=20,total=100,observed_at=now-50)
    assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(now,30,'boot2'),observed_at=now)
    detail=json.loads(merge_workload_observations(db,[original],now=now+1)[0]['detail'])
    assert 'progress_delta' not in detail


def test_future_or_wrong_identity_probes_are_rejected(tmp_path):
    db=Database(tmp_path); now=time.time(); original=run(now)
    assert not publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(now+60),observed_at=now+60)
    old=dict(db.identity,generation=0)
    assert not publish_workload_observation(db,original,old,state='RUNNING',detail=observation(now),observed_at=now)


def test_failed_probe_retains_newest_sidecar_counter_without_activity(tmp_path):
    db=Database(tmp_path); now=time.time(); original=run(now)
    original['detail']=json.dumps(dict(observation(now-500, 4),run_id=original['run_id'],observation_time=now-500))
    assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(now-20, 30),observed_at=now-20)
    assert publish_workload_observation(db,original,db.identity,state='UNKNOWN',detail={},observed_at=None,error='SSH timed out')
    displayed=merge_workload_observations(db,[original],now=now+1)[0]
    detail=json.loads(displayed['detail'])
    assert displayed['state']=='UNKNOWN'
    assert detail['progress']=={'completed':30,'total':100}
    assert detail['progress_observed_at']==now-20
    assert detail['observation_time'] is None
    assert detail.get('assigned_work_active') is not True
    assert not detail.get('processes')
    assert not detail.get('workers')
    assert not detail.get('progress_delta')


def test_no_counter_in_new_tail_preserves_original_measurement_time(tmp_path):
    db=Database(tmp_path); now=time.time(); original=run(now)
    assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(now-20, 30),observed_at=now-20)
    current=observation(now)
    current.pop('progress'); current.pop('progress_observed_at')
    assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=current,observed_at=now)
    detail=json.loads(merge_workload_observations(db,[original],now=now+1)[0]['detail'])
    assert detail['progress']=={'completed':30,'total':100}
    assert detail['progress_observed_at']==now-20
    assert detail['observation_time']==now
    assert not detail.get('progress_delta')


def test_unchanged_counter_keeps_original_progress_window(tmp_path):
    from jobman.board import _replica_change
    db=Database(tmp_path); now=time.time(); original=run(now)
    for seen,count in [(now-90,20),(now-60,25),(now-30,25)]:
        assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(seen,count),observed_at=seen)
    detail=json.loads(merge_workload_observations(db,[original],now=now+1)[0]['detail'])
    assert detail['last_progress_change_at']==now-60
    assert detail['progress_delta']==5
    assert detail['previous_progress']==dict(completed=20,total=100,observed_at=now-90)
    progress=dict(detail['progress'],observed_at=detail['progress_observed_at'])
    assert _replica_change(original,detail,progress,now=now)==(now-60,5)
    # Fresh unchanged reads must not renew the old increase beyond its window.
    later=now+250
    from unittest.mock import patch
    with patch('jobman.board_activity.time.time', return_value=later):
        assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=observation(later,25),observed_at=later)
    detail=json.loads(merge_workload_observations(db,[original],now=later+1)[0]['detail'])
    assert detail['last_progress_change_at']==now-60
    progress=dict(detail['progress'],observed_at=detail['progress_observed_at'])
    assert _replica_change(original,detail,progress,now=later)==(None,None)


def test_inspection_fields_are_bounded_and_sanitized(tmp_path):
    db=Database(tmp_path); now=time.time(); original=run(now)
    detail=observation(now)
    detail.update(log_tail='optimizer step 30\nAPI_KEY=do-not-persist',
                  wandb_urls=['https://wandb.ai/team/project/runs/abc123','https://evil.example/run'],
                  runtime_failure='RuntimeError: validation failed')
    detail['workers'][0].update(log_tail='worker optimizer step 30\nTOKEN=do-not-persist',
                               wandb_urls=['https://wandb.ai/team/project/runs/worker1'])
    assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=detail,observed_at=now)
    encoded=(tmp_path/'board-workload-observations.json').read_text()
    assert 'do-not-persist' not in encoded
    assert 'evil.example' not in encoded
    observed=json.loads(merge_workload_observations(db,[original],now=now+1)[0]['detail'])
    assert observed['log_tail'].startswith('optimizer step 30')
    assert observed['wandb_urls']==['https://wandb.ai/team/project/runs/abc123']
    assert observed['workers'][0]['log_tail'].startswith('worker optimizer step 30')
    assert observed['runtime_failure']=='RuntimeError: validation failed'


def test_old_receipts_are_pruned_to_fit_new_diagnostics(tmp_path,monkeypatch):
    import jobman.board_activity as activity
    db=Database(tmp_path); now=time.time()
    monkeypatch.setattr(activity,'MAX_BYTES',6000)
    for index in range(8):
        current=dict(run(now),run_id=f'run{index}')
        detail=observation(now-20+index)
        detail['log_tail']='Training sample ' + 'x'*2000
        assert publish_workload_observation(db,current,db.identity,state='RUNNING',detail=detail,observed_at=now-20+index)
    path=tmp_path/'board-workload-observations.json'
    value=json.loads(path.read_text())
    assert path.stat().st_size<=6000
    assert value['runs'][0]['run_id']=='run7'
    assert len(value['runs'])<8


def test_multiworker_logs_fit_board_detail_parser(tmp_path):
    from jobman.board import _detail_json
    db=Database(tmp_path); now=time.time(); original=run(now)
    detail=observation(now)
    detail['workers']=[dict(index=index,observed_at=now,boot_id='boot'+str(index),
                            log_tail='training sample αβγ '*1200,
                            processes=[dict(pid=1000+index*100+j,kind='trainer') for j in range(64)])
                       for index in range(16)]
    assert publish_workload_observation(db,original,db.identity,state='RUNNING',detail=detail,observed_at=now)
    displayed=merge_workload_observations(db,[original],now=now+1)[0]
    assert len(displayed['detail'])<=131072
    parsed=_detail_json(displayed['detail'])
    assert parsed['progress']['completed']==20
    assert len(parsed['workers'])==16
    assert all(worker['log_tail'] for worker in parsed['workers'])
