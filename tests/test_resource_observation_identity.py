import json

from jobman.database import Database


def make_database(tmp_path):
    db = Database(tmp_path)
    db.register_queue(name='q', config_path='/q.yaml', config_hash='a',
        config_json=json.dumps({'tpu': {'project': 'vision-mix', 'zone': 'us-east5-b', 'accelerator': 'v6e-32'}}))
    db.ensure_resources('q', 1, user='test')
    return db


def record(db, seen, state='READY', **kw):
    return db.record_resource_observation('q:0', vm_state=state,
        queued_resource_state='UNKNOWN', observed_at=seen, **kw)


def test_newer_error_invalidates_ready_and_delayed_success_cannot_restore_it(tmp_path):
    db = make_database(tmp_path)
    identity = db.resource_observation_identity('q:0')
    assert record(db, 100, expected_identity=identity)
    assert record(db, 102, 'UNKNOWN', error='transport failure', expected_identity=identity)
    assert not record(db, 101, expected_identity=identity)
    assert not record(db, 102, expected_identity=identity)
    row = db.resource_observations()['q:0']
    assert row['vm_state'] == 'UNKNOWN' and row['observed_at'] == 102
    assert record(db, 103, expected_identity=identity)
    assert db.resource_observations()['q:0']['error'] is None


def test_replacement_hides_prior_grant_and_rejects_inflight_old_probe(tmp_path):
    db = make_database(tmp_path)
    old = db.resource_observation_identity('q:0')
    assert record(db, 100, expected_identity=old)
    # Simulate a concurrent supervisor replacing the slot, not a cloud action.
    with db.transaction() as connection:
        connection.execute("UPDATE resources SET tpu_name='replacement', generation=generation+1 WHERE id='q:0'")
    assert db.resource_observations() == {}
    assert not record(db, 200, expected_identity=old)
    new = db.resource_observation_identity('q:0')
    assert record(db, 101, 'CREATING', expected_identity=new)
    assert db.resource_observations()['q:0']['vm_state'] == 'CREATING'


def test_queue_identity_change_rejects_delayed_probe_and_batch_never_regresses(tmp_path):
    db = make_database(tmp_path)
    old = db.resource_observation_identity('q:0')
    assert record(db, 100, expected_identity=old)
    db.register_queue(name='q', config_path='/q.yaml', config_hash='b',
        config_json=json.dumps({'tpu': {'project': 'vision-mix', 'zone': 'europe-west4-a', 'accelerator': 'v6e-32'}}))
    assert db.resource_observations() == {}
    assert not record(db, 200, expected_identity=old)
    assert record(db, 110)
    assert db.record_resource_observations([dict(resource_id='q:0', vm_state='CREATING',
        queued_resource_state='UNKNOWN', observed_at=105, error=None)]) == 0
    assert db.resource_observations()['q:0']['vm_state'] == 'READY'


def test_manual_reconcile_rejects_replacement_while_probe_runs(tmp_path):
    from jobman.board import CloudObservation, reconcile
    db = make_database(tmp_path)
    assert record(db, 100)
    class Probe:
        def observe(self, **kw):
            with db.transaction() as connection:
                connection.execute("UPDATE resources SET tpu_name='replacement' WHERE id='q:0'")
            return CloudObservation(vm_state='READY', queued_resource_state='ACTIVE', observed_at=200)
    reconcile(db, probe=Probe(), max_workers=1)
    assert db.resource_observations() == {}


def test_legacy_unbound_evidence_cannot_claim_replacement_is_ready(tmp_path):
    db = make_database(tmp_path)
    with db.transaction() as connection:
        connection.execute("INSERT INTO resource_observations(resource_id, vm_state, queued_resource_state, observed_at) VALUES ('q:0','READY','ACTIVE',100)")
    assert db.resource_observations() == {}
    assert record(db, 101)
    assert db.resource_observations()['q:0']['vm_state'] == 'READY'


def test_board_reads_grant_then_error_at_original_observation_times(tmp_path):
    from jobman.board import BoardRegistry, build_snapshot
    db = make_database(tmp_path)
    assert record(db, 100)
    granted = build_snapshot(db, BoardRegistry(), now=101)['resources'][0]
    assert granted['cloud_state'] == 'READY'
    assert granted['cloud_observed_at'] == 100
    assert granted['workload_activity']['state'] == 'UNVERIFIED'
    assert record(db, 102, 'UNKNOWN', error='describe failed')
    failed = build_snapshot(db, BoardRegistry(), now=103)['resources'][0]
    assert failed['cloud_state'] == 'UNKNOWN'
    assert failed['cloud_observed_at'] == 102
    assert failed['cloud_error'] == 'describe failed'
    assert not failed['verified_idle']


def test_board_does_not_attach_validated_old_observation_to_replaced_inventory(tmp_path, monkeypatch):
    from jobman.board import BoardRegistry, build_snapshot
    db = make_database(tmp_path)
    assert record(db, 100)
    original = db.instances
    def replace_between_reads(**kw):
        with db.transaction() as connection:
            connection.execute("UPDATE resources SET tpu_name='replacement', generation=generation+1 WHERE id='q:0'")
        return original(**kw)
    monkeypatch.setattr(db, 'instances', replace_between_reads)
    row = build_snapshot(db, BoardRegistry(), now=101)['resources'][0]
    assert row['tpu_name'] == 'replacement'
    assert row['cloud_state'] == 'UNKNOWN'
    assert row['cloud_observed_at'] is None
    assert not row['verified_idle']
