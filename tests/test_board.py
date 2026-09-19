from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import pytest
from threading import Thread
from urllib.request import urlopen

from click.testing import CliRunner
from http.server import ThreadingHTTPServer

from jobman.board import (
    AvailabilityProfile,
    BoardError,
    BoardRegistry,
    BucketObservation,
    BucketProbe,
    CloudObservation,
    CloudProbe,
    ExperimentConfig,
    UTCWindow,
    build_snapshot,
    _assert_board_command_is_class_a_free,
    load_registry,
    recommend_placements,
    reconcile,
)
from jobman.cli import cli
from jobman.database import Database
from jobman.board_server import make_handler


NOW = 1_800_000_000.0


def queue_config(
    *,
    zone: str = "us-east5-b",
    accelerator: str = "v6e-32",
    bucket: str = "artifacts-us-east5",
) -> str:
    return json.dumps(
        {
            "version": 4,
            "name": "q",
            "capacity": 1,
            "idle_timeout": "10m",
            "tpu": {
                "project": "test-project",
                "zone": zone,
                "accelerator": accelerator,
                "runtime_version": "v2-alpha-tpuv6e",
                "spot": True,
            },
            "storage": {"bucket": bucket, "mount": "/home/test/bucket"},
            "remote": {"user": "test", "files": []},
            "environment": {},
            "bootstrap": [],
        }
    )


def make_database(tmp_path: Path, **config_overrides) -> Database:
    database = Database(tmp_path)
    database.register_queue(
        name="q",
        config_path="/q.yaml",
        config_json=queue_config(**config_overrides),
        config_hash="abc",
    )
    database.ensure_resources("q", 1, user="test")
    return database


def registry(*, artifact_buckets=None) -> BoardRegistry:
    return BoardRegistry(
        experiments=[
            ExperimentConfig(
                id="experiment",
                title="Experiment",
                compatible_accelerators=["v6e-32"],
                allowed_regions=["us-east5"],
                artifact_buckets=artifact_buckets or {},
            )
        ]
    )


def test_explicit_resource_assignment_does_not_claim_workload_running(tmp_path):
    database = make_database(tmp_path)
    config = registry()
    config.experiments[0].assigned_resource_ids = ['q:0']
    snapshot = build_snapshot(database, config, now=NOW)
    experiment = snapshot['experiments'][0]
    assert experiment['jobman_status'] == 'UNSCHEDULED'
    assert experiment['assigned_resources'][0]['resource_id'] == 'q:0'
    assert experiment['assigned_resources'][0]['cloud_freshness'] == 'unknown'
    assert snapshot['resources'][0]['assigned_experiment_id'] == 'experiment'
    assert not snapshot['errors']


def dispatcher_receipt(database, *, observed_at=NOW, **resource_overrides):
    return {
        'schema_version': 1, 'observed_at': observed_at, 'mode': 'enabled',
        'resources': [{'resource_id': 'q:0', 'tpu_name': database.resource('q:0')['tpu_name'],
                       'observed_at': NOW, 'autostart_state': 'READY_TO_LAUNCH',
                       'reason': 'Compatible idle TPU', 'adapter': 'olmo', **resource_overrides}],
        'adapters': [{'name': 'olmo'}], 'errors': [],
    }


def test_dispatcher_visibility_is_local_read_only_and_not_ownership(tmp_path,monkeypatch):
    database=make_database(tmp_path)
    config=registry()
    config.experiments[0].assigned_resource_ids=['q:0']
    (database.root/'fleet-dispatch.json').write_text(json.dumps(dispatcher_receipt(database)))
    monkeypatch.setattr(subprocess,'run',lambda *a,**k: pytest.fail('Display must not probe APIs'))
    snapshot=build_snapshot(database,config,now=NOW+300)
    assert snapshot['dispatcher']['mode']=='enabled'
    assert snapshot['dispatcher']['freshness']=='fresh'
    assigned=snapshot['experiments'][0]['assigned_resources'][0]
    assert assigned['autostart_state']=='READY_TO_LAUNCH'
    assert assigned['autostart_reason']=='Compatible idle TPU'
    assert assigned['autostart_adapter']=='olmo'
    assert assigned['autostart_freshness']=='fresh'
    assert not assigned['verified_idle']
    assert assigned['cloud_freshness']=='unknown'
    assert snapshot['experiments'][0]['jobman_status']=='UNSCHEDULED'


@pytest.mark.parametrize('case', ['stale_receipt','stale_resource','wrong_name','wrong_id',
                                 'missing','malformed','future','duplicate','invalid_row'])
def test_dispatcher_unverified_decisions_are_unknown(tmp_path,case):
    database=make_database(tmp_path)
    payload=dispatcher_receipt(database)
    if case=='stale_receipt': payload['observed_at']=NOW-301
    if case=='stale_resource': payload['resources'][0]['observed_at']=NOW-301
    if case=='wrong_name': payload['resources'][0]['tpu_name']='previous-tpu'
    if case=='wrong_id': payload['resources'][0]['resource_id']='q:9'
    if case=='future': payload['observed_at']=NOW+1
    if case=='duplicate': payload['resources'].append(dict(payload['resources'][0]))
    if case=='invalid_row': payload['resources'][0]['observed_at']=True
    if case!='missing':
        (database.root/'fleet-dispatch.json').write_text('{broken' if case=='malformed' else json.dumps(payload))
    snapshot=build_snapshot(database,registry(),now=NOW)
    resource=snapshot['resources'][0]
    assert resource['autostart_state']=='UNKNOWN'
    assert resource['autostart_freshness']!='fresh'
    assert resource['autostart_adapter'] is None
    if case in {'missing','malformed','future','duplicate','stale_receipt'}:
        assert snapshot['dispatcher']['mode']=='unknown'


def test_resource_cannot_be_assigned_to_two_experiments():
    import pytest
    config = registry().model_dump()
    config['experiments'][0]['assigned_resource_ids'] = ['q:0']
    config['experiments'].append({**config['experiments'][0], 'id': 'other'})
    with pytest.raises(ValueError, match='only one experiment'):
        BoardRegistry.model_validate(config)


def test_missing_resource_assignment_is_reported(tmp_path):
    config = registry()
    config.experiments[0].assigned_resource_ids = ['missing:0']
    snapshot = build_snapshot(make_database(tmp_path), config, now=NOW)
    assert snapshot['experiments'][0]['assigned_resources'] == []
    assert 'assigned resource not found' in snapshot['errors'][0]


def availability_registry() -> BoardRegistry:
    return BoardRegistry(
        availability_profiles=[
            AvailabilityProfile(
                zone="us-east5-b",
                accelerator_family="v6e",
                mode="windowed",
                recommended_utc_windows=[UTCWindow(start="19:00", end="02:00")],
                avoid_utc_windows=[UTCWindow(start="04:00", end="09:00")],
                historical_probe_success_percent=6.2,
            )
        ]
    )


class FakeCloudProbe:
    def __init__(self, vm_state: str, queued_resource_state: str, error: str | None = None):
        self.vm_state = vm_state
        self.queued_resource_state = queued_resource_state
        self.error = error
        self.calls = []

    def observe(self, **kwargs) -> CloudObservation:
        self.calls.append(kwargs)
        return CloudObservation(
            vm_state=self.vm_state,
            queued_resource_state=self.queued_resource_state,
            observed_at=kwargs["observed_at"],
            error=self.error,
        )


class FakeBucketProbe:
    def __init__(self, *, location: str, location_type: str = "REGION"):
        self.location = location
        self.location_type = location_type
        self.calls = []

    def observe(self, **kwargs) -> BucketObservation:
        self.calls.append(kwargs)
        return BucketObservation(
            bucket=kwargs["bucket"],
            location_type=self.location_type,
            location=self.location,
            observed_at=kwargs["observed_at"],
        )


def test_registry_is_local_and_rejects_disallowed_artifact_region(tmp_path):
    path = tmp_path / "control-board.yaml"
    path.write_text(
        """
version: 1
experiments:
  - id: exp
    title: Example
    compatible_accelerators: [v6e-32]
    allowed_regions: [us-east5]
    artifact_buckets:
      europe-west4: [wrong-region]
"""
    )

    try:
        load_registry(path)
    except Exception as exc:
        assert "disallowed regions" in str(exc)
    else:
        raise AssertionError("registry accepted a disallowed artifact region")


def test_ignored_queue_is_absent_from_snapshot_and_reconciliation(tmp_path):
    database = make_database(tmp_path)
    registry_config = BoardRegistry(ignored_queues=["q"])
    probe = FakeCloudProbe("READY", "ACTIVE")

    observations = reconcile(
        database,
        probe=probe,
        ignored_queue_names=set(registry_config.ignored_queues),
        now=NOW,
    )
    snapshot = build_snapshot(database, registry_config, now=NOW)

    assert observations == []
    assert probe.calls == []
    assert snapshot["queues"] == []
    assert snapshot["resources"] == []
    assert snapshot["jobs"] == []
    assert snapshot["fleet"]["resource_slots"] == 0


def test_fresh_cloud_confirmation_alone_does_not_prove_verified_idle(tmp_path):
    database = make_database(tmp_path)
    database.update_resource("q:0", "READY")
    database.record_resource_observation(
        "q:0",
        vm_state="READY",
        queued_resource_state="ACTIVE",
        observed_at=NOW - 30,
    )

    snapshot = build_snapshot(database, BoardRegistry(), now=NOW)

    assert snapshot["fleet"]["verified_idle"] == 0
    assert snapshot["fleet"]["cloud_ready"] == 1
    assert snapshot["resources"][0]["verified_idle"] is False
    assert snapshot["resources"][0]["availability"]["state"] == "UNKNOWN"

    stale = build_snapshot(database, BoardRegistry(), now=NOW + 1000)
    assert stale["fleet"]["verified_idle"] == 0
    assert stale["resources"][0]["cloud_freshness"] == "stale"


def test_availability_tracker_handles_cross_midnight_window(tmp_path):
    database = make_database(tmp_path)
    database.mark_queue("q", "RUNNING", pid=123)
    now = datetime(2026, 9, 5, 0, 30, tzinfo=timezone.utc).timestamp()

    row = build_snapshot(database, availability_registry(), now=now)["availability"][0]

    assert row["recommended_utc_window"] == "19:00-02:00"
    assert row["window_state"] == "OPEN"
    assert row["next_window_start"] is None
    assert row["queue_states"] == {"RUNNING": 1}
    assert row["action"] == "PREFERRED_WINDOW"


def test_availability_tracker_reports_next_window_and_avoid_period(tmp_path):
    database = make_database(tmp_path)
    database.mark_queue("q", "RUNNING", pid=123)
    now = datetime(2026, 9, 5, 6, 30, tzinfo=timezone.utc).timestamp()

    row = build_snapshot(database, availability_registry(), now=now)["availability"][0]

    assert row["window_state"] == "AVOID"
    assert row["next_window_start"] == "2026-09-05T19:00:00Z"
    assert row["action"] == "AVOID"


def test_availability_cli_displays_cached_queue_state(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBMAN_STATE_DIR", str(tmp_path))
    database = make_database(tmp_path)
    database.mark_queue("q", "RUNNING", pid=123)
    (tmp_path / "control-board.yaml").write_text(
        """
version: 1
availability_profiles:
  - zone: us-east5-b
    accelerator_family: v6e
    mode: windowed
    recommended_utc_windows:
      - {start: "19:00", end: "02:00"}
"""
    )

    result = CliRunner().invoke(cli, ["board", "availability"])

    assert result.exit_code == 0, result.output
    assert "TPU availability tracker · UTC" in result.output
    assert "us-east5-b v6e" in result.output
    assert "19:00-02:00" in result.output
    assert "RUNNING=1" in result.output


def test_snapshot_reports_fresh_jobman_cloud_mismatch(tmp_path):
    database = make_database(tmp_path)
    database.update_resource("q:0", "BUSY")
    database.record_resource_observation(
        "q:0",
        vm_state="NOT_FOUND",
        queued_resource_state="NOT_FOUND",
        observed_at=NOW,
    )

    snapshot = build_snapshot(database, BoardRegistry(), now=NOW)

    assert snapshot["fleet"]["mismatches"] == 1
    assert snapshot["resources"][0]["mismatch"] == "JOBMAN_BUSY_CLOUD_NOT_FOUND"


def test_snapshot_reports_provisioning_resource_that_is_cloud_ready(tmp_path):
    database = make_database(tmp_path)
    job_id = create_job(database, name="capacity-hold")
    database.reserve_job("q", "q:0", lambda _value: 3600)
    database.update_resource("q:0", "PROVISIONING")
    database.record_resource_observation(
        "q:0",
        vm_state="READY",
        queued_resource_state="ACTIVE",
        observed_at=NOW,
    )

    snapshot = build_snapshot(database, BoardRegistry(), now=NOW)

    resource = snapshot["resources"][0]
    request = snapshot["capacity_requests"][0]
    assert resource["mismatch"] == "JOBMAN_PROVISIONING_CLOUD_READY"
    assert request["job_id"] == job_id
    assert request["status"] == "PROVISIONING"
    assert request["resource_state"] == "PROVISIONING"
    assert request["cloud_state"] == "READY"
    assert request["cloud_freshness"] == "fresh"
    assert request["cloud_error"] is None


def test_snapshot_accepts_cloud_queued_resource_still_provisioning(tmp_path):
    database = make_database(tmp_path)
    create_job(database, name="capacity-hold")
    database.reserve_job("q", "q:0", lambda _value: 3600)
    database.update_resource("q:0", "PROVISIONING")
    database.record_resource_observation(
        "q:0",
        vm_state="NOT_FOUND",
        queued_resource_state="PROVISIONING",
        observed_at=NOW,
    )

    snapshot = build_snapshot(database, BoardRegistry(), now=NOW)

    assert snapshot["resources"][0]["mismatch"] is None
    assert snapshot["resources"][0]["vm_state"] == "NOT_FOUND"
    assert snapshot["resources"][0]["cloud_state"] == "PROVISIONING"
    assert snapshot["capacity_requests"][0]["cloud_state"] == "PROVISIONING"
    assert snapshot["fleet"]["mismatches"] == 0


def test_snapshot_shows_provisioning_workload_as_capacity_request(tmp_path):
    database = make_database(tmp_path)
    job_id = create_job(database, name="gemma-evaluation")
    database.reserve_job("q", "q:0", lambda _value: 3600)
    database.update_resource("q:0", "PROVISIONING")
    database.record_resource_observation(
        "q:0",
        vm_state="NOT_FOUND",
        queued_resource_state="WAITING_FOR_RESOURCES",
        observed_at=NOW,
    )

    snapshot = build_snapshot(database, BoardRegistry(), now=NOW)

    assert snapshot["unclassified_jobs"] == []
    assert len(snapshot["capacity_requests"]) == 1
    assert snapshot["capacity_requests"][0]["job_id"] == job_id
    assert snapshot["capacity_requests"][0]["cloud_state"] == "WAITING_FOR_RESOURCES"
    assert snapshot["capacity_request_groups"][0]["count"] == 1


def test_reconcile_uses_exact_tpu_probe_and_persists_observation(tmp_path):
    database = make_database(tmp_path)
    probe = FakeCloudProbe("READY", "ACTIVE")

    observations = reconcile(database, probe=probe, now=NOW, max_workers=1)

    assert len(probe.calls) == 1
    assert probe.calls[0]["name"] == "test-jobman-q-1"
    assert probe.calls[0]["zone"] == "us-east5-b"
    assert observations[0]["vm_state"] == "READY"
    persisted = Database(tmp_path).resource_observations()["q:0"]
    assert persisted["queued_resource_state"] == "ACTIVE"
    assert persisted["observed_at"] == NOW


def test_reconcile_probe_error_preserves_last_exact_state_and_timestamp(tmp_path):
    database = make_database(tmp_path)
    database.record_resource_observation(
        "q:0",
        vm_state="READY",
        queued_resource_state="ACTIVE",
        observed_at=NOW - 30,
    )

    observations = reconcile(
        database,
        probe=FakeCloudProbe("UNKNOWN", "UNKNOWN", error="describe timed out"),
        now=NOW,
        max_workers=1,
    )

    assert observations == [
        {
            "resource_id": "q:0",
            "vm_state": "READY",
            "queued_resource_state": "ACTIVE",
            "observed_at": NOW - 30,
            "error": "describe timed out",
        }
    ]
    persisted = Database(tmp_path).resource_observations()["q:0"]
    assert persisted["vm_state"] == "READY"
    assert persisted["queued_resource_state"] == "ACTIVE"
    assert persisted["observed_at"] == NOW - 30
    assert persisted["error"] == "describe timed out"


def test_cloud_probe_never_calls_storage_or_list():
    commands = []

    def runner(command, **_kwargs):
        commands.append(command)
        output = "READY\n" if "tpu-vm" in command else "ACTIVE\n"
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    observation = CloudProbe(runner).observe(
        name="tpu-1",
        zone="us-east5-b",
        project="test-project",
        observed_at=NOW,
    )

    assert observation.vm_state == "READY"
    assert observation.queued_resource_state == "ACTIVE"
    assert len(commands) == 2
    assert all("storage" not in command for command in commands)
    assert all("list" not in command for command in commands)


def test_zero_class_a_policy_rejects_storage_lists_and_writes():
    forbidden = [
        ["gcloud", "storage", "buckets", "list"],
        ["gcloud", "storage", "ls", "gs://artifacts-us-east5"],
        ["gcloud", "storage", "cp", "x", "gs://artifacts-us-east5/x"],
        ["gcloud", "storage", "objects", "describe", "gs://bucket/object"],
    ]

    for command in forbidden:
        try:
            _assert_board_command_is_class_a_free(command)
        except BoardError as exc:
            assert "zero-Class-A policy" in str(exc)
        else:
            raise AssertionError(f"policy allowed forbidden command: {command}")


def test_bucket_probe_allows_only_class_b_bucket_metadata_read():
    commands = []

    def runner(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps({"locationType": "REGION", "location": "US-EAST5"}),
            stderr="",
        )

    observation = BucketProbe(runner).observe(
        bucket="artifacts-us-east5",
        project="test-project",
        observed_at=NOW,
    )

    assert observation.location == "us-east5"
    assert commands == [[
        "gcloud", "storage", "buckets", "describe", "gs://artifacts-us-east5",
        "--format=json", "--project", "test-project",
    ]]


def test_recommendation_rejects_cross_region_bucket_without_class_a(tmp_path):
    database = make_database(tmp_path)
    report = recommend_placements(
        database,
        registry(artifact_buckets={"us-east5": ["artifacts-us-east5"]}),
        "experiment",
        cloud_probe=FakeCloudProbe("NOT_FOUND", "NOT_FOUND"),
        bucket_probe=FakeBucketProbe(location="europe-west4"),
        now=NOW,
    )

    assert report["candidates"] == []
    assert any(
        "BUCKET_REGION_MISMATCH" in rejection["reason"]
        for rejection in report["rejections"]
    )
    assert report["gcs_operations"]["class_a"] == 0
    assert report["gcs_operations"]["class_b_bucket_metadata_reads"] == 1
    assert report["mutation_performed"] is False


def test_recommendation_requires_worker_evidence_for_warm_capacity(tmp_path):
    database = make_database(tmp_path)
    database.update_resource("q:0", "READY")
    report = recommend_placements(
        database,
        registry(artifact_buckets={"us-east5": ["artifacts-us-east5"]}),
        "experiment",
        cloud_probe=FakeCloudProbe("READY", "ACTIVE"),
        bucket_probe=FakeBucketProbe(location="us-east5"),
        now=NOW,
    )

    assert report["candidates"] == []
    assert report["gcs_operations"] == {
        "class_a": 0,
        "class_b_bucket_metadata_reads": 1,
    }


def test_unregistered_terminal_history_is_hidden_from_board_experiments(tmp_path):
    database = make_database(tmp_path)
    job_id = database.create_submission(
        "q",
        [
            {
                "submission_id": "failed",
                "task_name": "failed",
                "task_json": json.dumps({"retry_for": "1h"}),
                "snapshot_dir": "/snapshot/failed",
                "needs": [],
            }
        ],
        user="test",
    )[0]
    with database.transaction() as connection:
        connection.execute(
            "UPDATE jobs SET status='FAILED', last_error='boom' WHERE id=?",
            (job_id,),
        )

    snapshot = build_snapshot(database, BoardRegistry(), now=NOW)

    assert snapshot["experiments"] == []
    assert snapshot["jobs"][0]["status"] == "FAILED"


def test_board_status_json_is_read_only_and_normalized(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBMAN_STATE_DIR", str(tmp_path))
    database = make_database(tmp_path)
    database.update_resource("q:0", "READY")

    result = CliRunner().invoke(cli, ["board", "status", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["fleet"]["resource_slots"] == 1
    assert payload["fleet"]["verified_idle"] == 0
    assert payload["resources"][0]["cloud_freshness"] == "unknown"
    assert database.resource("q:0")["status"] == "READY"


@pytest.mark.parametrize('mode', ['dry-run', 'observe-only'])
def test_dispatcher_cli_shows_non_launching_mode_and_resource_decisions(monkeypatch,tmp_path,mode):
    monkeypatch.setenv('JOBMAN_STATE_DIR',str(tmp_path))
    monkeypatch.setattr('jobman.board.time.time',lambda:NOW)
    database=make_database(tmp_path)
    config=registry()
    config.experiments[0].assigned_resource_ids=['q:0']
    (tmp_path/'control-board.yaml').write_text(config.model_dump_json())
    receipt=dispatcher_receipt(database)
    receipt['mode']=mode
    (tmp_path/'fleet-dispatch.json').write_text(json.dumps(receipt))
    runner=CliRunner()
    status=runner.invoke(cli,['board','status'])
    assert status.exit_code==0, status.output
    assert f'Dispatcher · {mode} · fresh' in status.output
    where=runner.invoke(cli,['board','where','experiment'])
    assert where.exit_code==0, where.output
    assert f'dispatcher: {mode} (fresh)' in where.output
    assert 'READY_TO_LAUNCH (fresh) — Compatible idle TPU' in where.output
    as_json=runner.invoke(cli,['board','where','experiment','--json'])
    assert as_json.exit_code==0, as_json.output
    payload=json.loads(as_json.output)
    assert payload['dispatcher']['mode']==mode
    assert payload['assigned_resources'][0]['autostart_state']=='READY_TO_LAUNCH'


def create_job(database: Database, *, name: str = "workload") -> str:
    return database.create_submission(
        "q",
        [
            {
                "submission_id": name,
                "task_name": name,
                "task_json": json.dumps({"retry_for": "1h"}),
                "snapshot_dir": f"/snapshot/{name}",
                "needs": [],
            }
        ],
        user="test",
    )[0]


def test_completed_experiment_keeps_capacity_request_separate(tmp_path):
    database = make_database(tmp_path)
    job_id = create_job(database, name="capacity-hold")
    database.attach_experiment_job("experiment", job_id, "CAPACITY_REQUEST", now=NOW)
    database.set_experiment_lifecycle("experiment", "COMPLETED", now=NOW)

    snapshot = build_snapshot(database, registry(), now=NOW + 1)

    experiment = snapshot["experiments"][0]
    assert experiment["lifecycle"] == "COMPLETED"
    assert experiment["job_id"] is None
    assert experiment["jobman_status"] == "UNSCHEDULED"
    assert snapshot["capacity_requests"][0]["job_id"] == job_id
    assert snapshot["capacity_requests"][0]["experiment_id"] == "experiment"
    assert snapshot["capacity_requests"][0]["region"] == "us-east5"
    assert snapshot["capacity_requests"][0]["accelerator_type"] == "v6e-32"
    assert snapshot["capacity_request_groups"] == [
        {
            "region": "us-east5",
            "accelerator_type": "v6e-32",
            "count": 1,
            "requests": snapshot["capacity_requests"],
        }
    ]
    assert snapshot["unclassified_jobs"] == []
    assert database.jobs(job_id=job_id)[0]["status"] == "QUEUED"


def test_explicit_heartbeat_controls_workload_freshness_and_progress(tmp_path):
    database = make_database(tmp_path)
    job_id = create_job(database)
    database.attach_experiment_job("experiment", job_id, "WORKLOAD", now=NOW - 10)
    database.record_workload_heartbeat(
        "experiment",
        job_id=job_id,
        phase="evaluating",
        completed_units=42,
        total_units=100,
        detail="shard 1",
        observed_at=NOW - 5,
    )

    experiment = build_snapshot(database, registry(), now=NOW)["experiments"][0]

    assert experiment["workload_freshness"] == "fresh"
    assert experiment["phase"] == "evaluating"
    assert experiment["progress"] == {"completed": 42, "total": 100}
    assert experiment["heartbeat_detail"] == "shard 1"


def test_shard_ledger_drives_cross_region_progress_and_freshness(tmp_path):
    database = make_database(tmp_path)
    database.set_experiment_lifecycle("experiment", "ACTIVE", now=NOW - 20)
    job_id = create_job(database)
    database.attach_experiment_job("experiment", job_id, "WORKLOAD", now=NOW - 20)
    database.register_experiment_shards(
        "experiment", ["0001", "0002"], now=NOW - 15
    )
    database.reserve_job("q", "q:0", lambda _value: 3600)
    database.start_attempt(job_id, "q:0")
    claim = database.claim_experiment_shard(
        "experiment",
        job_id=job_id,
        job_attempt_number=1,
        lease_seconds=600,
        now=NOW - 10,
    )
    database.complete_shard_claim(claim["claim_token"], now=NOW - 5)

    experiment = build_snapshot(database, registry(), now=NOW)["experiments"][0]

    assert experiment["phase"] == "sharded"
    assert experiment["progress"] == {"completed": 1, "total": 2}
    assert experiment["shards"]["succeeded"] == 1
    assert experiment["shards"]["pending"] == 1
    assert experiment["workload_freshness"] == "fresh"


def test_unregistered_active_jobs_are_classified_without_becoming_experiments(tmp_path):
    database = make_database(tmp_path)
    hold_id = create_job(database, name="managed-capacity-hold")
    workload_id = create_job(database, name="unknown-eval")

    snapshot = build_snapshot(database, BoardRegistry(), now=NOW)

    assert snapshot["experiments"] == []
    assert [row["job_id"] for row in snapshot["capacity_requests"]] == [hold_id]
    assert [row["job_id"] for row in snapshot["unclassified_jobs"]] == [workload_id]


def test_cli_complete_and_attach_do_not_mutate_job(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBMAN_STATE_DIR", str(tmp_path))
    database = make_database(tmp_path)
    job_id = create_job(database, name="capacity-hold")
    (tmp_path / "control-board.yaml").write_text(
        """
version: 1
experiments:
  - id: experiment
    title: Experiment
    compatible_accelerators: [v6e-32]
    allowed_regions: [us-east5]
"""
    )

    attached = CliRunner().invoke(
        cli,
        [
            "board", "experiment", "attach-job", "experiment", job_id,
            "--role", "capacity-request",
        ],
    )
    completed = CliRunner().invoke(
        cli, ["board", "experiment", "complete", "experiment"]
    )

    assert attached.exit_code == 0, attached.output
    assert completed.exit_code == 0, completed.output
    assert Database(tmp_path).jobs(job_id=job_id)[0]["status"] == "QUEUED"
    snapshot = build_snapshot(
        Database(tmp_path), load_registry(tmp_path / "control-board.yaml")
    )
    assert snapshot["experiments"][0]["lifecycle"] == "COMPLETED"
    assert snapshot["capacity_requests"][0]["job_id"] == job_id


def test_dashboard_serves_cached_snapshot(tmp_path):
    database = make_database(tmp_path)
    database.register_experiment_shards("experiment", ["0001"], now=NOW)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(database, registry()))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/snapshot", timeout=2
        ) as response:
            payload = json.load(response)
            status = response.status
        assert status == 200
        assert payload["experiments"][0]["experiment_id"] == "experiment"
        assert payload["fleet"]["resource_slots"] == 1
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/experiments/experiment/shards",
            timeout=2,
        ) as response:
            shards = json.load(response)
        assert shards["summary"]["pending"] == 1
        assert shards["shards"][0]["shard_id"] == "0001"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("completed", [False, True])
def test_shared_worker_summary_respects_experiment_completion(tmp_path, monkeypatch, completed):
    database = make_database(tmp_path)
    monkeypatch.setattr("jobman.board._shared_inference_status", lambda *args, **kwargs: {
        "experiment": {"completed": 3840, "total": 3840,
                       "observed_at": NOW, "freshness": "fresh"}
    })
    if completed:
        database.set_experiment_lifecycle("experiment", "COMPLETED", now=NOW)
    experiment = build_snapshot(database, registry(), now=NOW + 1)["experiments"][0]
    assert experiment["activity"]["state"] == ("COMPLETED" if completed else "UNVERIFIED")
    assert experiment["progress"]["completed"] == 3840
