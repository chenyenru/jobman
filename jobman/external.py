"""Controller-owned external attempts. Freshness expiry never proves loss."""
from __future__ import annotations

import json
import time
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS external_runs (
    run_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    shard_id TEXT NOT NULL,
    claim_token TEXT NOT NULL UNIQUE,
    resource_id TEXT NOT NULL REFERENCES resources(id),
    tpu_name TEXT NOT NULL,
    zone TEXT NOT NULL,
    worker_ids_json TEXT,
    placement_json TEXT,
    state TEXT NOT NULL,
    created_at REAL NOT NULL,
    observed_at REAL,
    lease_expires_at REAL,
    absent_since REAL,
    detail TEXT,
    output_uri TEXT,
    output_checksum TEXT,
    FOREIGN KEY(experiment_id, shard_id)
      REFERENCES experiment_shards(experiment_id, shard_id)
);

"""


PARTITION_GUARDS = """
BEGIN IMMEDIATE;
CREATE TRIGGER IF NOT EXISTS external_partition_overlap_insert
BEFORE INSERT ON external_runs WHEN NEW.state IN ('LAUNCHING','RUNNING','UNKNOWN')
BEGIN
 SELECT RAISE(ABORT, 'external worker ownership overlaps') WHERE EXISTS (
   SELECT 1 FROM external_runs old WHERE old.resource_id=NEW.resource_id
   AND old.state IN ('LAUNCHING','RUNNING','UNKNOWN') AND (
     NEW.worker_ids_json IS NULL OR old.worker_ids_json IS NULL OR EXISTS (
       SELECT 1 FROM json_each(NEW.worker_ids_json) a JOIN json_each(old.worker_ids_json) b ON a.value=b.value)));
 SELECT RAISE(ABORT, 'partition experiment already has an active placement') WHERE EXISTS (
   SELECT 1 FROM external_runs old WHERE old.experiment_id=NEW.experiment_id
   AND old.state IN ('LAUNCHING','RUNNING','UNKNOWN')
   AND (NEW.worker_ids_json IS NOT NULL OR old.worker_ids_json IS NOT NULL));
END;
CREATE TRIGGER IF NOT EXISTS external_placement_immutable
BEFORE UPDATE OF resource_id,tpu_name,worker_ids_json,placement_json ON external_runs
WHEN NEW.resource_id IS NOT OLD.resource_id OR NEW.tpu_name IS NOT OLD.tpu_name
 OR NEW.worker_ids_json IS NOT OLD.worker_ids_json OR NEW.placement_json IS NOT OLD.placement_json
BEGIN SELECT RAISE(ABORT, 'external placement identity is immutable'); END;
DROP INDEX IF EXISTS external_one_owner_per_resource;
CREATE UNIQUE INDEX IF NOT EXISTS external_one_whole_owner_per_resource
ON external_runs(resource_id) WHERE worker_ids_json IS NULL AND state IN ('LAUNCHING','RUNNING','UNKNOWN');
COMMIT;
"""


def initialize(connection):
    connection.executescript(SCHEMA)
    columns = {r[1] for r in connection.execute('PRAGMA table_info(external_runs)')}
    for name in ('worker_ids_json', 'placement_json'):
        if name not in columns:
            connection.execute('ALTER TABLE external_runs ADD COLUMN ' + name + ' TEXT')
    connection.executescript(PARTITION_GUARDS)


class ExternalRuns:
    def __init__(self, database):
        self.db = database

    def resolve_resources(self, resource_ids):
        """Resolve approved stable slots afresh before probing or recovering.

        A VM name belongs to one attempt, not the recovery configuration.
        These identities establish neither readiness nor idleness. After
        verifying both, pass the identity to claim(expected_identity=...).
        Unknown resource IDs are omitted; no capacity is provisioned here.
        """
        with self.db.connect() as connection:
            return {
                resource_id: identity
                for resource_id in sorted(set(resource_ids))
                if (identity := self.db._observation_identity(connection, resource_id)) is not None
            }

    def rows(self, experiment_id=None):
        sql = "SELECT * FROM external_runs"
        args = ()
        if experiment_id is not None:
            sql += " WHERE experiment_id=?"
            args = (experiment_id,)
        with self.db.connect() as c:
            return [dict(r) for r in c.execute(sql + " ORDER BY created_at, run_id", args)]

    def claim(self, experiment_id, shard_id, resource_id, *, expected_tpu_name=None,
              expected_identity=None, now=None, placement=None):
        now = time.time() if now is None else now
        token = uuid.uuid4().hex
        with self.db.transaction() as c:
            shard = c.execute("SELECT * FROM experiment_shards WHERE experiment_id=? AND shard_id=?",
                              (experiment_id, shard_id)).fetchone()
            state = c.execute("SELECT lifecycle FROM experiment_states WHERE experiment_id=?",
                              (experiment_id,)).fetchone()
            if not state or state['lifecycle'] != 'ACTIVE' or not shard or shard['status'] != 'PENDING':
                raise ValueError('external claim requires an ACTIVE experiment and PENDING shard')
            resource = c.execute("SELECT r.*, q.config_json FROM resources r JOIN queues q ON q.name=r.queue_name WHERE r.id=?",
                                 (resource_id,)).fetchone()
            if resource is None:
                raise ValueError('unknown external resource')
            if (expected_identity is not None
                    and self.db._observation_identity(c, resource_id) != expected_identity):
                raise ValueError('resource identity changed after observation')
            if expected_tpu_name is not None and resource['tpu_name'] != expected_tpu_name:
                raise ValueError('resource identity changed after observation')
            config = json.loads(resource['config_json'])['tpu']
            zone = config['zone']
            workers_json = placement_json = None
            if placement is not None:
                workers = placement.get('worker_ids')
                if (config.get('accelerator') != 'v6e-64'
                        or not isinstance(workers, list) or len(workers) != 8
                        or any(type(w) is not int or not 0 <= w < 16 for w in workers)
                        or len(set(workers)) != 8
                        or placement.get('tpu_name') != resource['tpu_name']):
                    raise ValueError('partition claim requires eight distinct workers on the exact v6e-64')
                workers_json = json.dumps(sorted(workers))
                placement_json = json.dumps(placement, sort_keys=True, separators=(',', ':'))
            c.execute("""INSERT INTO external_runs(run_id,experiment_id,shard_id,claim_token,
                      resource_id,tpu_name,zone,state,created_at,worker_ids_json,placement_json)
                      VALUES(?,?,?,?,?,?,?,'LAUNCHING',?,?,?)""",
                      (token,experiment_id,shard_id,token,resource_id,resource['tpu_name'],zone,now,workers_json,placement_json))
            c.execute("""UPDATE experiment_shards SET status='CLAIMED',current_attempt_id=NULL,
                      current_claim_token=?,updated_at=? WHERE experiment_id=? AND shard_id=?""",
                      (token,now,experiment_id,shard_id))
        return next(r for r in self.rows(experiment_id) if r['claim_token'] == token)

    def observe(self, token, state, *, detail='', output_uri=None, output_checksum=None, now=None):
        """ABSENT is a positive process/lock or cloud NOT_FOUND probe, never SSH failure.

        Two absence observations >=30s apart are required. Launch uncertainty
        is held >=10min, beyond the workload adapter's 5min launch deadline.
        """
        if state not in {'RUNNING','ABSENT','UNKNOWN','SUCCEEDED'}:
            raise ValueError('invalid external observation')
        if state == 'SUCCEEDED' and (not output_uri or not output_checksum):
            raise ValueError('completion requires verified durable output and checksum')
        now = time.time() if now is None else now
        with self.db.transaction() as c:
            run = c.execute("SELECT * FROM external_runs WHERE claim_token=?", (token,)).fetchone()
            if not run:
                raise ValueError('unknown external claim')
            shard = c.execute("SELECT * FROM experiment_shards WHERE experiment_id=? AND shard_id=?",
                              (run['experiment_id'],run['shard_id'])).fetchone()
            if run['state'] in {'LOST','SUCCEEDED'} or shard['current_claim_token'] != token:
                raise ValueError('external claim was completed or superseded')
            if state == 'UNKNOWN':
                c.execute("UPDATE external_runs SET state='UNKNOWN',absent_since=NULL,detail=? WHERE run_id=?",
                          (detail,run['run_id']))
            elif state == 'ABSENT':
                first = run['absent_since']
                lost = first is not None and now-first >= 30 and now-run['created_at'] >= 600
                c.execute("UPDATE external_runs SET state=?,observed_at=?,absent_since=?,detail=? WHERE run_id=?",
                          ('LOST' if lost else 'UNKNOWN',now,first if first is not None else now,detail,run['run_id']))
                if lost:
                    c.execute("""UPDATE experiment_shards SET status='PENDING',current_claim_token=NULL,
                              current_attempt_id=NULL,updated_at=? WHERE experiment_id=? AND shard_id=?""",
                              (now,run['experiment_id'],run['shard_id']))
            else:
                c.execute("""UPDATE external_runs SET state=?,observed_at=?,lease_expires_at=?,
                          absent_since=NULL,detail=?,output_uri=?,output_checksum=? WHERE run_id=?""",
                          (state,now,now+300,detail,output_uri,output_checksum,run['run_id']))
                if state == 'SUCCEEDED':
                    c.execute("""UPDATE experiment_shards SET status='SUCCEEDED',updated_at=?
                              WHERE experiment_id=? AND shard_id=?""", (now,run['experiment_id'],run['shard_id']))
        return next(r for r in self.rows(run['experiment_id']) if r['claim_token'] == token)
