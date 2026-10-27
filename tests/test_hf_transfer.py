import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from jobman import hf_transfer as hf
from jobman.cli import cli
from jobman.config import ConfigError, load_queue, load_submission
from jobman.database import Database
from jobman.service import submit
from tests.test_config import write_queue, write_task
from tests.test_cloud import TaskRuntime


def fixture():
    data = {"model.bin": b"model", "optimizer/state": b"optimizer", "rng.json": b"rng", "progress.json": b"step"}
    roles = ["model", "optimizer", "rng", "data_progress"]
    manifest = dict(version=1, experiment_id="example", checkpoint_id="step-10", step=10,
                    public=True, resumable=True, files=[
                        dict(path=name, size=len(value), sha256=hashlib.sha256(value).hexdigest(), role=role)
                        for (name, value), role in zip(data.items(), roles)])
    payload = hf._json(manifest)
    ref = dict(repo_id="alice/jobman-example", revision="a" * 40,
               manifest="checkpoints/step-10/manifest.json", manifest_sha256=hashlib.sha256(payload).hexdigest())
    remote = {"checkpoints/step-10/" + name: value for name, value in data.items()}
    remote[ref["manifest"]] = payload
    return manifest, ref, remote


def test_download_pins_exact_objects_and_reuses_verified_cache(tmp_path):
    manifest, ref, remote = fixture()
    calls = []
    def fetch(reference, name, target):
        assert reference == ref
        calls.append(name)
        target.write_bytes(remote[name])
    target = hf.download_checkpoint(ref, tmp_path, fetch=fetch)
    assert len(calls) == 5
    assert target.joinpath("optimizer/state").read_bytes() == b"optimizer"
    assert hf.download_checkpoint(ref, tmp_path, fetch=fetch) == target
    assert len(calls) == 5
    target.joinpath("model.bin").write_bytes(b"broken")
    with pytest.raises(ValueError, match="completed checkpoint is corrupt"):
        hf.download_checkpoint(ref, tmp_path, fetch=fetch)


def test_failed_download_never_exposes_checkpoint_and_retry_reuses_good_files(tmp_path):
    _, ref, remote = fixture()
    calls = []
    def broken(reference, name, target):
        calls.append(name)
        target.write_bytes(b"truncated" if name.endswith("optimizer/state") else remote[name])
    with pytest.raises(ValueError, match="integrity failed"):
        hf.download_checkpoint(ref, tmp_path, fetch=broken)
    identity = hashlib.sha256(hf._json(ref)).hexdigest()
    assert not (tmp_path / identity).exists()
    assert (tmp_path / (identity + ".partial") / "model.bin").exists()
    def fetch(reference, name, target):
        calls.append(name)
        target.write_bytes(remote[name])
    hf.download_checkpoint(ref, tmp_path, fetch=fetch)
    assert calls.count(ref["manifest"]) == 1
    assert calls.count("checkpoints/step-10/model.bin") == 1
    assert calls.count("checkpoints/step-10/optimizer/state") == 2


def test_bad_manifest_digest_stops_before_artifacts(tmp_path):
    _, ref, _ = fixture()
    calls = []
    def fetch(reference, name, target):
        calls.append(name)
        target.write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifest integrity"):
        hf.download_checkpoint(ref, tmp_path, fetch=fetch)
    assert calls == [ref["manifest"]]


@pytest.mark.parametrize("path", ["../secret", "/absolute", "a/../b", "a//b", "a\\b", ".env", "token", "manifest.json", "manifest.json/x"])
def test_unsafe_manifest_paths_rejected(path):
    manifest, _, _ = fixture()
    manifest["files"][0]["path"] = path
    with pytest.raises(ValueError):
        hf.validate_manifest(manifest)


def test_requires_public_consent_and_full_resume_roles():
    manifest, _, _ = fixture()
    manifest["public"] = False
    with pytest.raises(ValueError, match="public"):
        hf.publish_checkpoint("unused", manifest)
    manifest["public"] = True
    manifest["files"] = manifest["files"][:1]
    with pytest.raises(ValueError, match="optimizer, rng, and data_progress"):
        hf.validate_manifest(manifest)
    manifest["resumable"] = False
    hf.validate_manifest(manifest)


def fake_api(monkeypatch, tmp_path, *, private=False, gated=False):
    monkeypatch.setattr(hf, "_latest_payload", lambda *args, **kwargs: None)
    class Operation:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
    commits = []
    class API:
        def whoami(self): return {"name": "alice"}
        def create_repo(self, **kwargs):
            assert kwargs == dict(repo_id="alice/jobman-example", repo_type="model", private=False, exist_ok=True)
        def model_info(self, **kwargs): return SimpleNamespace(private=private, gated=gated, sha="b" * 40)
        def create_commit(self, **kwargs):
            commits.append(kwargs)
            for op in kwargs["operations"]:
                if isinstance(op.path_or_fileobj, Path):
                    assert op.path_or_fileobj.is_file()
            return SimpleNamespace(oid="a" * 40)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=API, CommitOperationAdd=Operation))
    manifest, ref, remote = fixture()
    for item in manifest["files"]:
        path = tmp_path / item["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(remote["checkpoints/step-10/" + item["path"]])
    return API(), commits, manifest, ref


def test_publish_single_atomic_commit_with_frozen_allowlisted_files(monkeypatch, tmp_path):
    api, commits, manifest, ref = fake_api(monkeypatch, tmp_path)
    (tmp_path / "private-unlisted.txt").write_text("must not upload")
    assert hf.publish_checkpoint(tmp_path, manifest, api=api) == ref
    assert len(commits) == 1
    assert commits[0]["parent_commit"] == "b" * 40
    assert len(commits[0]["operations"]) == 6
    assert any(op.path_in_repo == "latest.json" for op in commits[0]["operations"])


@pytest.mark.parametrize("private,gated", [(True, False), (False, "auto")])
def test_no_visibility_changes_or_upload_to_private_gated_repo(monkeypatch, tmp_path, private, gated):
    api, commits, manifest, _ = fake_api(monkeypatch, tmp_path, private=private, gated=gated)
    with pytest.raises(ValueError, match="public and ungated"):
        hf.publish_checkpoint(tmp_path, manifest, api=api)
    assert not commits


def test_changed_source_or_symlink_cannot_be_published(monkeypatch, tmp_path):
    api, commits, manifest, _ = fake_api(monkeypatch, tmp_path)
    (tmp_path / "model.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        hf.publish_checkpoint(tmp_path, manifest, api=api)
    (tmp_path / "model.bin").unlink()
    (tmp_path / "model.bin").symlink_to(tmp_path / "rng.json")
    with pytest.raises(ValueError, match="symlink"):
        hf.publish_checkpoint(tmp_path, manifest, api=api)
    assert not commits


def test_cross_region_submission_snapshots_downloader_and_reference(tmp_path):
    _, ref, _ = fixture()
    a = write_queue(tmp_path / "central", name="central")
    b = write_queue(tmp_path / "east", name="east", tpu=dict(zone="us-east1-b", accelerator="v5p-16", runtime_version="v2-alpha-tpuv5", spot=True), storage=dict(bucket="east-bucket", mount="/home/test/bucket"))
    task = write_task(tmp_path / "task", hf_checkpoint=ref)
    db = Database(tmp_path / "state")
    job_id = submit(task, [a, b], database=db, autostart=False)[0]
    assert db.eligible_queues(job_id) == ["central", "east"]
    snapshot = Path(db.jobs(job_id=job_id)[0]["snapshot_dir"])
    assert json.loads((snapshot / "hf_checkpoint.json").read_text()) == ref
    assert (snapshot / "hf_transfer.py").read_bytes() == Path(hf.__file__).read_bytes()
    assert json.loads((snapshot / "task.json").read_text())["hf_checkpoint"] == ref


def test_mutable_checkpoint_ref_rejected_before_submission(tmp_path):
    _, ref, _ = fixture()
    ref["revision"] = "main"
    path = write_task(tmp_path, hf_checkpoint=ref)
    with pytest.raises(ConfigError, match="immutable"):
        load_submission(path, num_workers=2)


def test_every_selected_worker_stages_before_running_without_credentials(tmp_path):
    _, ref, _ = fixture()
    runtime = TaskRuntime(load_queue(write_queue(tmp_path)), [0, 0])
    task = dict(source={"mode": "preinstalled"}, run={"script": "run.sh", "workers": "all"}, hf_checkpoint=ref)
    result = runtime.run_task(name="tpu", job_id="job", attempt=1, task=task,
                              snapshot_dir=tmp_path, log_dir=tmp_path / "logs")
    assert result.outcome == "SUCCEEDED"
    assert len(runtime.scripts) == 2
    for script in runtime.scripts:
        assert script.index("JOBMAN_CHECKPOINT_DIR=$(python3") < script.index("\nbash ")
        assert "export JOBMAN_CHECKPOINT_DIR" in script
        assert "HF_TOKEN" not in script and "gcloud storage" not in script
        assert "set -euo pipefail" in script


def test_cli_download_uses_pinned_reference(monkeypatch, tmp_path):
    _, ref, _ = fixture()
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(ref))
    monkeypatch.setattr(hf, "download_checkpoint", lambda actual, dest: Path(dest) / "verified" if actual == ref else None)
    result = CliRunner().invoke(cli, ["checkpoint", "download", str(path), str(tmp_path / "cache")])
    assert result.exit_code == 0, result.output
    assert result.output.strip().endswith("cache/verified")


@pytest.mark.parametrize("name", ["weights/.zarray", "weights/.zattrs", "weights/.zgroup", "optimizer/.metadata"])
def test_standard_checkpoint_metadata_is_publishable(name):
    manifest, _, _ = fixture()
    manifest["files"][1]["path"] = name
    hf.validate_manifest(manifest)


def test_staging_failure_does_not_start_workload(tmp_path):
    import subprocess
    _, ref, _ = fixture()
    runtime = TaskRuntime(load_queue(write_queue(tmp_path)), [0, 0])
    task = dict(source={"mode": "preinstalled"}, run={"script": "run.sh", "workers": [0]}, hf_checkpoint=ref)
    runtime.run_task(name="tpu", job_id="job", attempt=1, task=task,
                     snapshot_dir=tmp_path, log_dir=tmp_path / "logs")
    # Execute the generated shell locally with only the downloader mocked out.
    home = tmp_path / "worker"
    run = home / ".local/state/jobman/jobs/job/attempt-1/run.sh"
    run.parent.mkdir(parents=True)
    marker = tmp_path / "workload-started"
    run.write_text(f"touch '{marker}'\n")
    script = runtime.scripts[0].replace("/home/test", str(home))
    script = "python3() { return 42; }\n" + script
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert result.returncode == 42
    assert not marker.exists()


def selector():
    return dict(mode="latest", repo_id="alice/jobman-example", experiment_id="example")


def test_latest_resolution_pins_metadata_before_reading_manifest(monkeypatch):
    manifest, ref, _ = fixture()
    calls = []
    def metadata(url, **kwargs):
        assert kwargs == {"token": False}
        return SimpleNamespace(commit_hash="a" * 40)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        get_hf_file_metadata=metadata, hf_hub_url=lambda *args, **kwargs: "public-url"))
    def payload(repo, revision):
        calls.append((repo, revision))
        return hf._json(manifest)
    monkeypatch.setattr(hf, "_latest_payload", payload)
    assert hf.resolve_latest_checkpoint(selector()) == ref
    assert calls == [(ref["repo_id"], ref["revision"])]


@pytest.mark.parametrize("change", [dict(resumable=False), dict(experiment_id="another")])
def test_latest_refuses_wrong_experiment_or_weights_only(monkeypatch, change):
    manifest, _, _ = fixture()
    manifest.update(change)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        get_hf_file_metadata=lambda *a, **k: SimpleNamespace(commit_hash="a" * 40),
        hf_hub_url=lambda *a, **k: "public-url"))
    monkeypatch.setattr(hf, "_latest_payload", lambda *a: hf._json(manifest))
    with pytest.raises(ValueError, match="full resumable state"):
        hf.resolve_latest_checkpoint(selector())


def test_each_new_attempt_resolves_latest_but_same_attempt_reuses_receipt(monkeypatch, tmp_path):
    _, ref, _ = fixture()
    calls = []
    def resolve(value):
        calls.append(value)
        return dict(ref, revision=("a" if len(calls) == 1 else "b") * 40)
    monkeypatch.setattr(hf, "resolve_latest_checkpoint", resolve)
    a = tmp_path / "attempt-1" / "checkpoint-selection.json"
    b = tmp_path / "attempt-2" / "checkpoint-selection.json"
    assert hf.resolve_attempt_checkpoint(selector(), a)["revision"] == "a" * 40
    assert hf.resolve_attempt_checkpoint(selector(), a)["revision"] == "a" * 40
    assert hf.resolve_attempt_checkpoint(selector(), b)["revision"] == "b" * 40
    assert len(calls) == 2
    assert json.loads(b.read_text())["selector"] == selector()


def test_resolution_failure_leaves_no_receipt_or_worker_launch(monkeypatch, tmp_path):
    def fail(value):
        raise OSError("hub unavailable")
    monkeypatch.setattr(hf, "resolve_latest_checkpoint", fail)
    runtime = TaskRuntime(load_queue(write_queue(tmp_path)), [0, 0])
    task = dict(source={"mode": "preinstalled"}, run={"script": "run.sh", "workers": "all"}, hf_checkpoint=selector())
    result = runtime.run_task(name="tpu", job_id="job", attempt=1, task=task,
                              snapshot_dir=tmp_path, log_dir=tmp_path / "logs")
    assert result.outcome == "INFRA_ERROR"
    assert "hub unavailable" in result.detail
    assert not runtime.scripts
    assert not (tmp_path / "logs/checkpoint-selection.json").exists()


def test_all_workers_share_one_resolved_reference_and_retry_advances(monkeypatch, tmp_path):
    _, ref, _ = fixture()
    calls, copied = [], []
    def resolve(value):
        calls.append(value)
        return dict(ref, revision=("a" if len(calls) == 1 else "b") * 40)
    monkeypatch.setattr(hf, "resolve_latest_checkpoint", resolve)
    runtime = TaskRuntime(load_queue(write_queue(tmp_path)), [0, 0])
    original_scp = runtime._scp_command
    def scp(name, worker, local, remote):
        if str(local).endswith("hf_checkpoint.json"):
            copied.append(json.loads(Path(local).read_text()))
        return original_scp(name, worker, local, remote)
    runtime._scp_command = scp
    task = dict(source={"mode": "preinstalled"}, run={"script": "run.sh", "workers": "all"}, hf_checkpoint=selector())
    for attempt in (1, 2):
        result = runtime.run_task(name="tpu", job_id="job", attempt=attempt, task=task,
                                  snapshot_dir=tmp_path, log_dir=tmp_path / f"attempt-{attempt}")
        assert result.outcome == "SUCCEEDED"
    assert len(calls) == 2
    assert [x["revision"] for x in copied] == ["a" * 40, "a" * 40, "b" * 40, "b" * 40]


@pytest.mark.parametrize("new_step,advances", [(9, False), (10, False), (11, True)])
def test_late_upload_does_not_roll_latest_backward(monkeypatch, tmp_path, new_step, advances):
    api, commits, manifest, _ = fake_api(monkeypatch, tmp_path)
    previous = hf._json(manifest)
    def read(repo, revision, **kwargs):
        assert revision == "b" * 40
        return None if kwargs.get("filename") else previous
    monkeypatch.setattr(hf, "_latest_payload", read)
    manifest["step"] = new_step
    if new_step != 10:
        manifest["checkpoint_id"] = f"step-{new_step}"
    hf.publish_checkpoint(tmp_path, manifest, api=api)
    assert any(op.path_in_repo == "latest.json" for op in commits[0]["operations"]) == advances
    assert commits[0]["parent_commit"] == "b" * 40


def test_model_only_upload_does_not_update_latest(monkeypatch, tmp_path):
    api, commits, manifest, _ = fake_api(monkeypatch, tmp_path)
    manifest["resumable"] = False
    hf.publish_checkpoint(tmp_path, manifest, api=api)
    assert not any(op.path_in_repo == "latest.json" for op in commits[0]["operations"])


def test_cannot_overwrite_version_referenced_by_latest(monkeypatch, tmp_path):
    api, commits, manifest, _ = fake_api(monkeypatch, tmp_path)
    previous = hf._json(manifest)
    monkeypatch.setattr(hf, "_latest_payload", lambda *a, **k: previous)
    manifest["resumable"] = False
    with pytest.raises(ValueError, match="checkpoint_id already"):
        hf.publish_checkpoint(tmp_path, manifest, api=api)
    assert not commits


def test_dynamic_selector_is_snapshotted_without_network_resolution(monkeypatch, tmp_path):
    def unexpected(*a, **k):
        pytest.fail("submission must not resolve a checkpoint")
    monkeypatch.setattr(hf, "resolve_latest_checkpoint", unexpected)
    task = write_task(tmp_path / "task", hf_checkpoint=selector())
    queue = write_queue(tmp_path / "queue")
    db = Database(tmp_path / "state")
    job = submit(task, queue, database=db, autostart=False)[0]
    saved = json.loads(db.jobs(job_id=job)[0]["task_json"])
    assert saved["hf_checkpoint"] == selector()
