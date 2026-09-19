import pytest
from jobman.database import Database

def make(tmp_path):
 d=Database(tmp_path);d.register_queue(name='q',config_path='/q',config_json='{}',config_hash='x');d.ensure_resources('q',1,user='test');return d,d.resources('q')[0]

def test_handoff_advances_identity_once(tmp_path):
 d,r=make(tmp_path);assert d.handoff_capacity_identity(r['id'],r['tpu_name'],'replacement',0)==1
 assert d.resource(r['id'])['tpu_name']=='replacement'
 with pytest.raises(ValueError,match='identity changed'):d.handoff_capacity_identity(r['id'],r['tpu_name'],'other',0)

def test_foreign_slot_identity_rejected(tmp_path):
 d,r=make(tmp_path);d.ensure_resources('q',2,user='test');other=d.resources('q')[1]
 with pytest.raises(ValueError,match='already belongs'):d.handoff_capacity_identity(r['id'],r['tpu_name'],other['tpu_name'],0)

def test_native_owner_blocks(tmp_path):
 d,r=make(tmp_path)
 job=d.create_submission('q',[{'submission_id':'j','task_name':'j','task_json':'{}','snapshot_dir':'/j','needs':[]}],user='test')[0]
 with d.transaction() as c:c.execute("UPDATE jobs SET status='RUNNING',current_resource=? WHERE id=?",(r['id'],job))
 with pytest.raises(ValueError,match='Native owner'):d.handoff_capacity_identity(r['id'],r['tpu_name'],'replacement',0)

def test_external_owner_blocks(tmp_path):
 from tests.test_external import setup
 d,store,run=setup(tmp_path);r=d.resource('q:0')
 with pytest.raises(ValueError,match='External owner'):
  d.handoff_capacity_identity(r['id'],r['tpu_name'],'replacement',r['generation'])
 assert d.resource('q:0')['tpu_name']==r['tpu_name']
