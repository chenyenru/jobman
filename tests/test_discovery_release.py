import pytest
from jobman.database import Database

def setup(tmp_path, name='rebecca-discovered-test'):
 d=Database(tmp_path);d.register_queue(name=name,config_path='/q',config_json='{}',config_hash='h');d.ensure_resources(name,1,user='test');r=d.resources(name)[0];return d,r

def test_unused_stopped_registration_can_be_released(tmp_path):
 d,r=setup(tmp_path);d.release_unused_discovery_registration(r['id'],r['tpu_name']);assert d.resources(r['queue_name'])==[]

def test_identity_and_queue_guards(tmp_path):
 d,r=setup(tmp_path)
 with pytest.raises(ValueError):d.release_unused_discovery_registration(r['id'],'wrong')
 d.mark_queue(r['queue_name'],'RUNNING')
 with pytest.raises(ValueError):d.release_unused_discovery_registration(r['id'],r['tpu_name'])

def test_canonical_registration_never_removed(tmp_path):
 d,r=setup(tmp_path,'canonical')
 with pytest.raises(ValueError):d.release_unused_discovery_registration(r['id'],r['tpu_name'])
