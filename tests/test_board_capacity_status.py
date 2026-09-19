import json
from jobman.board_capacity_status import read_capacity_status


def read(tmp_path, entry, now=100):
    (tmp_path/'capacity-recovery-status.json').write_text(json.dumps({'resources':{'q:0':entry}}))
    return read_capacity_status(tmp_path,[{'resource_id':'q:0','tpu_name':'old','region':'east','accelerator':'v6e-8'}],now=now)


def test_replacement_identity_and_pending_state(tmp_path):
    result=read(tmp_path,dict(resource='q:0',replacement='new',checked_at=99,action='replacement-waiting',cloud_state='WAITING_FOR_RESOURCES'))
    row=result['requests'][0]
    assert row['request_name']=='new' and row['replacement']
    assert row['cloud_state']=='WAITING_FOR_RESOURCES' and row['freshness']=='fresh'


def test_quota_block_does_not_claim_cloud_capacity(tmp_path):
    row=read(tmp_path,dict(resource='q:0',checked_at=99,action='blocked',error='Quota exceeded'))['requests'][0]
    assert row['cloud_state']=='UNKNOWN' and row['reason']=='Quota exhausted'


def test_stale_and_future_evidence(tmp_path):
    for stamp,expected in [(1,'stale'),(301,'unknown')]:
        row=read(tmp_path,dict(resource='q:0',checked_at=stamp,cloud_state='ACTIVE'),now=300)['requests'][0]
        assert row['freshness']==expected


def test_mismatched_identity_is_not_displayed(tmp_path):
    result=read(tmp_path,dict(resource='other:0',checked_at=99))
    assert result['error'] and result['requests']==[]


def test_missing_optional_receipt(tmp_path):
    assert read_capacity_status(tmp_path,[],now=100) is None
