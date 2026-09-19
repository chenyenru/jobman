import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from jobman.database import Database
from jobman.external import ExternalRuns
from tests.test_board import make_database, NOW


def setup(tmp_path):
    db = make_database(tmp_path, accelerator='v6e-64')
    for exp in ('sft','rlvr','other'):
        db.register_experiment_shards(exp, ['main','second'])
    return db, ExternalRuns(db)


def placement(db, workers):
    return {'worker_ids': list(workers), 'tpu_name': db.resource('q:0')['tpu_name']}


def claim(db, store, exp, workers=None, shard='main'):
    return store.claim(exp, shard, 'q:0', now=NOW,
                       placement=placement(db, workers) if workers is not None else None)


def test_two_disjoint_jobs_and_whole_resource_exclusion(tmp_path):
    db, store = setup(tmp_path)
    a = claim(db,store,'sft',range(8))
    b = claim(db,store,'rlvr',range(8,16))
    assert a['resource_id'] == b['resource_id']
    assert len(store.rows()) == 2
    with pytest.raises(sqlite3.IntegrityError,match='overlaps'):
        claim(db,store,'other')


@pytest.mark.parametrize('left,right', [(None,range(8)), (range(8),None), (range(8),range(1,9)), (None,None)])
def test_overlap_rejected_in_both_directions(tmp_path,left,right):
    db, store = setup(tmp_path)
    claim(db,store,'sft',left)
    with pytest.raises(sqlite3.IntegrityError):
        claim(db,store,'rlvr',right)
    assert len(store.rows()) == 1


def test_uncertainty_keeps_ownership_and_only_lost_half_is_freed(tmp_path):
    db, store = setup(tmp_path)
    a = claim(db,store,'sft',range(8))
    b = claim(db,store,'rlvr',range(8,16))
    store.observe(a['run_id'],'UNKNOWN',now=NOW+700)
    with pytest.raises(sqlite3.IntegrityError):
        claim(db,store,'other',range(8))
    store.observe(a['run_id'],'ABSENT',now=NOW+701)
    store.observe(a['run_id'],'ABSENT',now=NOW+732)
    claim(db,store,'other',range(8))
    assert next(r for r in store.rows() if r['run_id']==b['run_id'])['state']=='LAUNCHING'


def test_one_active_placement_across_shards(tmp_path):
    db, store = setup(tmp_path)
    claim(db,store,'sft',range(8))
    with pytest.raises(sqlite3.IntegrityError,match='active placement'):
        claim(db,store,'sft',range(8,16),shard='second')


@pytest.mark.parametrize('workers',[[],list(range(7)),list(range(9)),[0]*8,[True,*range(1,8)],list(range(9,17))])
def test_invalid_scopes_rejected(tmp_path,workers):
    db, store = setup(tmp_path)
    with pytest.raises(ValueError):
        claim(db,store,'sft',workers)
    assert store.rows()==[]


def test_concurrent_competing_claims_only_one_wins(tmp_path):
    db,store = setup(tmp_path)
    def attempt(exp):
        try:return claim(db,store,exp,range(8))['run_id']
        except sqlite3.IntegrityError:return None
    with ThreadPoolExecutor(2) as pool:
        results=list(pool.map(attempt,('sft','rlvr')))
    assert len([r for r in results if r])==1


def test_reinitialization_preserves_both_owners(tmp_path):
    db, store = setup(tmp_path)
    claim(db,store,'sft',range(8));claim(db,store,'rlvr',range(8,16))
    before=store.rows()
    assert ExternalRuns(Database(db.root)).rows()==before


def test_old_schema_upgrade_preserves_whole_owner(tmp_path):
    db, store = setup(tmp_path)
    claim(db,store,'sft')
    before=store.rows()
    # Temporary test DB only; recreate the old table shape to exercise migration.
    with db.connect() as c:
        c.executescript('DROP TRIGGER external_partition_overlap_insert; DROP TRIGGER external_placement_immutable; DROP INDEX external_one_whole_owner_per_resource; ALTER TABLE external_runs DROP COLUMN worker_ids_json; ALTER TABLE external_runs DROP COLUMN placement_json; CREATE UNIQUE INDEX external_one_owner_per_resource ON external_runs(resource_id) WHERE state IN (\'LAUNCHING\',\'RUNNING\',\'UNKNOWN\');')
    upgraded=ExternalRuns(Database(db.root))
    assert upgraded.rows()==before
    with pytest.raises(sqlite3.IntegrityError):claim(db,upgraded,'rlvr',range(8))
