import json
import threading

import pytest
from click.testing import CliRunner

from jobman.cli import cli
from jobman.config import parse_duration
from jobman.database import Database


EXPERIMENT = "cross-region-eval"


def register_queue(db: Database, name: str, zone: str) -> None:
    config = {
        "tpu": {
            "zone": zone,
            "accelerator": "v5p-64",
            "runtime_version": "v2-alpha-tpuv5",
            "spot": True,
        }
    }
    db.register_queue(
        name=name,
        config_path=f"/{name}.yaml",
        config_json=json.dumps(config),
        config_hash=f"hash-{name}",
    )
    db.ensure_resources(name, 1, user="test")


def start_workload(db: Database, queue_name: str, alias: str) -> str:
    job_id = db.create_submission(
        queue_name,
        [
            {
                "submission_id": alias,
                "task_name": alias,
                "task_json": json.dumps({"retry_for": "1h"}),
                "snapshot_dir": f"/snapshot/{alias}",
                "needs": [],
            }
        ],
        user="test",
    )[0]
    db.reserve_job(queue_name, f"{queue_name}:0", parse_duration)
    db.start_attempt(job_id, f"{queue_name}:0")
    db.attach_experiment_job(EXPERIMENT, job_id, "WORKLOAD")
    return job_id


def cross_region_database(tmp_path) -> tuple[Database, str, str]:
    db = Database(tmp_path)
    db.set_experiment_lifecycle(EXPERIMENT, "ACTIVE")
    register_queue(db, "central", "us-central1-a")
    register_queue(db, "east", "us-east5-b")
    central_job = start_workload(db, "central", "central-worker")
    east_job = start_workload(db, "east", "east-worker")
    return db, central_job, east_job


def test_shard_manifest_registration_is_explicit_and_idempotent(tmp_path):
    db = Database(tmp_path)

    assert db.register_experiment_shards(EXPERIMENT, ["0001", "0002"]) == 2
    assert db.register_experiment_shards(EXPERIMENT, ["0002", "0001"]) == 0
    summary = db.experiment_shard_summary(EXPERIMENT)
    assert {key: value for key, value in summary.items() if key != "updated_at"} == {
        "total": 2,
        "pending": 2,
        "claimed": 0,
        "succeeded": 0,
        "failed": 0,
    }
    assert summary["updated_at"] is not None
    assert [row["shard_id"] for row in db.experiment_shards(EXPERIMENT)] == [
        "0001",
        "0002",
    ]


def test_only_one_region_can_claim_the_same_shard(tmp_path):
    db, central_job, east_job = cross_region_database(tmp_path)
    db.register_experiment_shards(EXPERIMENT, ["0001"])
    claims = []

    def claim(job_id):
        row = db.claim_experiment_shard(
            EXPERIMENT,
            job_id=job_id,
            job_attempt_number=1,
            lease_seconds=600,
        )
        claims.append(dict(row) if row else None)

    threads = [
        threading.Thread(target=claim, args=(job_id,))
        for job_id in (central_job, east_job)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    winners = [claim for claim in claims if claim]
    assert len(winners) == 1
    assert winners[0]["region"] in {"us-central1", "us-east5"}
    assert winners[0]["tpu_name"] in {
        "test-jobman-central-1",
        "test-jobman-east-1",
    }


def test_expired_claim_moves_regions_and_preserves_attempt_history(tmp_path):
    db, central_job, east_job = cross_region_database(tmp_path)
    db.register_experiment_shards(EXPERIMENT, ["0001"], now=900)
    first = db.claim_experiment_shard(
        EXPERIMENT,
        job_id=central_job,
        job_attempt_number=1,
        lease_seconds=10,
        now=1000,
    )
    second = db.claim_experiment_shard(
        EXPERIMENT,
        job_id=east_job,
        job_attempt_number=1,
        lease_seconds=10,
        now=1011,
    )
    completed = db.complete_shard_claim(
        second["claim_token"],
        output_uri="gs://east-results/eval/0001/result.json",
        output_checksum="sha256:abc",
        detail="validated",
        now=1012,
    )
    repeated = db.complete_shard_claim(
        second["claim_token"],
        output_uri="gs://east-results/eval/0001/result.json",
        output_checksum="sha256:abc",
        detail="validated",
        now=1013,
    )

    assert first["region"] == "us-central1"
    assert completed["region"] == repeated["region"] == "us-east5"
    assert [row["outcome"] for row in db.shard_attempts(EXPERIMENT)] == [
        "EXPIRED",
        "SUCCEEDED",
    ]
    shard = db.experiment_shards(EXPERIMENT)[0]
    assert shard["status"] == "SUCCEEDED"
    assert shard["region"] == "us-east5"
    assert shard["tpu_name"] == "test-jobman-east-1"
    assert shard["output_checksum"] == "sha256:abc"
    with pytest.raises(ValueError, match="no longer active"):
        db.complete_shard_claim(first["claim_token"], now=1013)


def test_retryable_failure_returns_shard_to_pool(tmp_path):
    db, central_job, east_job = cross_region_database(tmp_path)
    db.register_experiment_shards(EXPERIMENT, ["0001"])
    first = db.claim_experiment_shard(
        EXPERIMENT,
        job_id=central_job,
        job_attempt_number=1,
        lease_seconds=600,
    )

    failed = db.fail_shard_claim(
        first["claim_token"], detail="spot worker disappeared", retryable=True
    )
    second = db.claim_experiment_shard(
        EXPERIMENT,
        job_id=east_job,
        job_attempt_number=1,
        lease_seconds=600,
    )

    assert failed["outcome"] == "FAILED_RETRYABLE"
    assert second["shard_id"] == "0001"
    assert second["region"] == "us-east5"


def test_job_attempt_end_releases_unfinished_shard_immediately(tmp_path):
    db, central_job, east_job = cross_region_database(tmp_path)
    db.register_experiment_shards(EXPERIMENT, ["0001"])
    first = db.claim_experiment_shard(
        EXPERIMENT,
        job_id=central_job,
        job_attempt_number=1,
        lease_seconds=3600,
    )

    assert db.finish_attempt(
        central_job,
        outcome="PREEMPTED",
        detail="spot capacity reclaimed",
        worker_results={},
        backoff_seconds=0,
    ) == "RETRY_WAIT"
    second = db.claim_experiment_shard(
        EXPERIMENT,
        job_id=east_job,
        job_attempt_number=1,
        lease_seconds=600,
    )

    assert second["shard_id"] == first["shard_id"] == "0001"
    assert second["region"] == "us-east5"
    assert [row["outcome"] for row in db.shard_attempts(EXPERIMENT)] == [
        "JOB_ATTEMPT_ENDED",
        "CLAIMED",
    ]


def test_supervisor_recovery_releases_unfinished_shard(tmp_path):
    db, central_job, east_job = cross_region_database(tmp_path)
    db.register_experiment_shards(EXPERIMENT, ["0001"])
    first = db.claim_experiment_shard(
        EXPERIMENT,
        job_id=central_job,
        job_attempt_number=1,
        lease_seconds=3600,
    )

    recovered = db.recover_active_jobs("central")
    second = db.claim_experiment_shard(
        EXPERIMENT,
        job_id=east_job,
        job_attempt_number=1,
        lease_seconds=600,
    )

    assert [row["id"] for row in recovered] == [central_job]
    assert second["shard_id"] == first["shard_id"] == "0001"
    assert [row["outcome"] for row in db.shard_attempts(EXPERIMENT)] == [
        "JOB_ATTEMPT_ENDED",
        "CLAIMED",
    ]


def test_heartbeat_renews_lease_and_expired_token_cannot_report(tmp_path):
    db, central_job, _east_job = cross_region_database(tmp_path)
    db.register_experiment_shards(EXPERIMENT, ["0001"], now=900)
    claim = db.claim_experiment_shard(
        EXPERIMENT,
        job_id=central_job,
        job_attempt_number=1,
        lease_seconds=10,
        now=1000,
    )

    renewed = db.heartbeat_shard_claim(
        claim["claim_token"], lease_seconds=20, now=1005
    )

    assert renewed["lease_expires_at"] == 1025
    with pytest.raises(ValueError, match="lease expired"):
        db.complete_shard_claim(claim["claim_token"], now=1026)
    with pytest.raises(ValueError, match="lease expired"):
        db.fail_shard_claim(
            claim["claim_token"], detail="late failure", now=1026
        )


def test_shard_cli_claim_and_status(monkeypatch, tmp_path):
    db, central_job, _east_job = cross_region_database(tmp_path)
    db.register_experiment_shards(EXPERIMENT, ["0001"])
    monkeypatch.setenv("JOBMAN_STATE_DIR", str(tmp_path))

    claim_result = CliRunner().invoke(
        cli,
        [
            "shard",
            "claim",
            EXPERIMENT,
            central_job,
            "--attempt",
            "1",
            "--lease",
            "10m",
        ],
    )
    assert claim_result.exit_code == 0, claim_result.output
    claim = json.loads(claim_result.output)
    assert claim["claimed"] is True
    assert claim["region"] == "us-central1"

    status_result = CliRunner().invoke(
        cli, ["shard", "status", EXPERIMENT, "--json", "--history"]
    )
    assert status_result.exit_code == 0, status_result.output
    status = json.loads(status_result.output)
    assert status["summary"]["claimed"] == 1
    assert status["shards"][0]["tpu_name"] == "test-jobman-central-1"
    assert status["attempts"][0]["claim_token"] == claim["claim_token"]
