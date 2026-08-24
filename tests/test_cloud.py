import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from jobman.cloud import (
    CloudError,
    CloudRuntime,
    PermanentCloudError,
    ProvisionCancelled,
    stale_tpu_host_aliases,
    tpu_region,
)
from jobman.config import load_queue
from tests.test_config import write_queue


class BucketRuntime(CloudRuntime):
    def __init__(self, queue, metadata=None, returncode=0):
        super().__init__(queue)
        self.metadata = metadata
        self.returncode = returncode

    def _run(self, command, **kwargs):
        return subprocess.CompletedProcess(
            command, self.returncode,
            stdout=json.dumps(self.metadata) if self.metadata is not None else "not-json",
            stderr="permission denied" if self.returncode else "",
        )


def test_bucket_must_be_exact_regional_match(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    BucketRuntime(queue, {"location": "US-CENTRAL1", "locationType": "region"}).validate_bucket_region()
    with pytest.raises(PermanentCloudError, match="must be regional"):
        BucketRuntime(queue, {"location": "US", "locationType": "multi-region"}).validate_bucket_region()
    with pytest.raises(PermanentCloudError, match="but TPU zone"):
        BucketRuntime(queue, {"location": "US-EAST1", "locationType": "region"}).validate_bucket_region()
    with pytest.raises(PermanentCloudError, match="parse metadata"):
        BucketRuntime(queue).validate_bucket_region()


def test_bucket_accepts_gcloud_snake_case_location_type(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    BucketRuntime(queue, {"location": "US-CENTRAL1", "location_type": "region"}).validate_bucket_region()


def test_bucket_metadata_permission_failure_is_fail_closed(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    with pytest.raises(PermanentCloudError):
        BucketRuntime(queue, returncode=1).validate_bucket_region()


def test_tpu_zone_region_supports_standard_and_ai_zones():
    assert tpu_region("us-central1-a") == "us-central1"
    assert tpu_region("us-central1-ai1a") == "us-central1"
    with pytest.raises(PermanentCloudError):
        tpu_region("global")


def test_provisioning_can_be_cancelled_without_cloud_mutation(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    with pytest.raises(ProvisionCancelled):
        CloudRuntime(queue).ensure_ready("tpu", deadline=10**20, should_stop=lambda: True)


def test_mount_validation_script_is_valid_and_checks_exact_mount(tmp_path):
    queue = load_queue(write_queue(tmp_path))

    class CaptureRuntime(CloudRuntime):
        def __init__(self, loaded):
            super().__init__(loaded)
            self.scripts = []

        def _run_ssh(self, name, worker, script, log):
            self.scripts.append(script)
            return 0

        def _run(self, command, **kwargs):
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    runtime = CaptureRuntime(queue)
    runtime.prepare("tpu", tmp_path / "logs")
    mount_script = runtime.scripts[0]
    assert "--mountpoint" in mount_script
    assert "packages.cloud.google.com/apt" in mount_script
    assert "DPkg::Lock::Timeout=3600" in mount_script
    assert "wait_for_apt_locks" in mount_script
    assert "/var/cache/apt/archives/lock" in mount_script
    assert "install -y gcsfuse" in mount_script
    assert 'sudo chown "$(id -u):$(id -g)" "$mount_path"' in mount_script
    assert "unmounted bucket path is not empty" in mount_script
    assert mount_script.index('if ! mountpoint -q "$mount_path"') < mount_script.index(
        'sudo mkdir -p "$mount_path"'
    )
    assert mount_script.index("sudo chown") < mount_script.index("gcsfuse --implicit-dirs")
    assert mount_script.index("install -y gcsfuse") < mount_script.index("gcsfuse --implicit-dirs")
    assert 'if ! gcsfuse --implicit-dirs "$bucket" "$mount_path"' in mount_script
    assert 'mountpoint -q "$mount_path" || exit 2' in mount_script
    assert subprocess.run(["bash", "-n"], input=mount_script, text=True).returncode == 0


def test_mount_preparation_runs_workers_in_parallel(tmp_path):
    queue = load_queue(write_queue(tmp_path, bootstrap=[]))
    barrier = threading.Barrier(2)
    workers = []
    lock = threading.Lock()

    class ParallelMountRuntime(CloudRuntime):
        def _run_ssh(self, name, worker, script, log):
            with lock:
                workers.append(worker)
            barrier.wait(timeout=5)
            return 0

    ParallelMountRuntime(queue).prepare("tpu", tmp_path / "logs")
    assert sorted(workers) == [0, 1]


def test_bootstrap_runs_workers_in_parallel_after_all_mounts(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    barrier = threading.Barrier(2)
    mounted = set()
    bootstrapped = []
    lock = threading.Lock()

    class ParallelBootstrapRuntime(CloudRuntime):
        def _run(self, command, **kwargs):
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        def _run_ssh(self, name, worker, script, log):
            if "gcsfuse --implicit-dirs" in script:
                with lock:
                    mounted.add(worker)
                return 0
            with lock:
                assert mounted == {0, 1}
                bootstrapped.append(worker)
            barrier.wait(timeout=5)
            return 0

    ParallelBootstrapRuntime(queue).prepare("tpu", tmp_path / "logs")
    assert sorted(bootstrapped) == [0, 1]


@pytest.mark.parametrize("returncode,gone", [(255, False), (1, True)])
def test_bootstrap_transport_or_preemption_failure_is_retryable(
    tmp_path, returncode, gone
):
    queue = load_queue(write_queue(tmp_path))

    class LostBootstrapRuntime(CloudRuntime):
        def _run(self, command, **kwargs):
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        def _run_ssh(self, name, worker, script, log):
            if "gcsfuse --implicit-dirs" in script:
                return 0
            return returncode if worker == 1 else 0

        def node_is_gone(self, name):
            return gone

    with pytest.raises(CloudError, match="bootstrap preparation lost worker 1") as raised:
        LostBootstrapRuntime(queue).prepare("tpu", tmp_path / "logs")
    assert not isinstance(raised.value, PermanentCloudError)


def test_bootstrap_script_failure_remains_permanent(tmp_path):
    queue = load_queue(write_queue(tmp_path))

    class FailedBootstrapRuntime(CloudRuntime):
        def _run(self, command, **kwargs):
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        def _run_ssh(self, name, worker, script, log):
            if "gcsfuse --implicit-dirs" in script:
                return 0
            return 1 if worker == 1 else 0

        def node_is_gone(self, name):
            return False

    with pytest.raises(PermanentCloudError, match="bootstrap step 0 failed on worker 1"):
        FailedBootstrapRuntime(queue).prepare("tpu", tmp_path / "logs")


def test_bootstrap_transport_loss_takes_priority_across_workers(tmp_path):
    queue = load_queue(write_queue(tmp_path))

    class MixedBootstrapRuntime(CloudRuntime):
        def _run(self, command, **kwargs):
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        def _run_ssh(self, name, worker, script, log):
            if "gcsfuse --implicit-dirs" in script:
                return 0
            return [1, 255][worker]

        def node_is_gone(self, name):
            return False

    with pytest.raises(CloudError, match="bootstrap preparation lost worker 1") as raised:
        MixedBootstrapRuntime(queue).prepare("tpu", tmp_path / "logs")
    assert not isinstance(raised.value, PermanentCloudError)


def test_parallel_mount_failure_remains_deterministic_and_fail_closed(tmp_path):
    queue = load_queue(write_queue(tmp_path, bootstrap=[]))
    barrier = threading.Barrier(2)
    workers = []
    lock = threading.Lock()

    class FailedMountRuntime(CloudRuntime):
        def _run_ssh(self, name, worker, script, log):
            with lock:
                workers.append(worker)
            barrier.wait(timeout=5)
            return 1 if worker == 1 else 0

        def node_is_gone(self, name):
            return False

    with pytest.raises(PermanentCloudError, match="worker 1"):
        FailedMountRuntime(queue).prepare("tpu", tmp_path / "logs")
    assert sorted(workers) == [0, 1]


@pytest.mark.parametrize("returncode,gone", [(255, False), (1, True)])
def test_mount_transport_or_preemption_failure_is_retryable(
    tmp_path, returncode, gone
):
    queue = load_queue(write_queue(tmp_path, bootstrap=[]))

    class LostMountRuntime(CloudRuntime):
        def _run_ssh(self, name, worker, script, log):
            return returncode if worker == 1 else 0

        def node_is_gone(self, name):
            return gone

    with pytest.raises(CloudError, match="lost worker 1") as raised:
        LostMountRuntime(queue).prepare("tpu", tmp_path / "logs")
    assert not isinstance(raised.value, PermanentCloudError)


def test_stale_tpu_host_aliases_are_narrowly_parsed():
    output = """
ssh-keygen -f "/home/alice/.ssh/google_compute_known_hosts" -R "tpu.123-0-ab+c"
ssh-keygen -f "/home/alice/.ssh/known_hosts" -R "github.com"
ssh-keygen -f "/tmp/other" -R "tpu.not-trusted"
"""
    assert stale_tpu_host_aliases(output) == ("tpu.123-0-ab+c",)


def test_ssh_retries_once_after_verified_stale_tpu_host_key(
    tmp_path, monkeypatch
):
    queue = load_queue(write_queue(tmp_path))
    runtime = CloudRuntime(queue)
    calls = []

    def fake_run_once(name, worker, script, log):
        calls.append((name, worker, script, log))
        return 255 if len(calls) == 1 else 0

    monkeypatch.setattr(runtime, "_run_ssh_once", fake_run_once)
    monkeypatch.setattr(runtime, "node_is_gone", lambda _name: False)
    monkeypatch.setattr(runtime, "_clear_stale_tpu_host_keys", lambda log: True)
    assert runtime._run_ssh(
        "replacement-tpu", 0, "true", tmp_path / "worker-0.log"
    ) == 0
    assert len(calls) == 2


def test_ssh_watchdog_stops_gcloud_when_tpu_is_terminal(tmp_path, monkeypatch):
    queue = load_queue(write_queue(tmp_path))
    runtime = CloudRuntime(queue)
    monkeypatch.setattr(runtime, "_SSH_STATE_POLL_SECONDS", 0.01)
    monkeypatch.setattr(runtime, "_SSH_TERMINATE_GRACE_SECONDS", 0.1)
    monkeypatch.setattr(runtime, "node_is_gone", lambda _name: True)
    monkeypatch.setattr(
        runtime,
        "_ssh_command",
        lambda _name, _worker, _script: [
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
        ],
    )
    log = tmp_path / "worker-0.log"

    started = time.monotonic()
    returncode = runtime._run_ssh_once("preempted-tpu", 0, "true", log)

    assert returncode == 255
    assert time.monotonic() - started < 2
    assert "terminal state" in log.read_text()


class TaskRuntime(CloudRuntime):
    def __init__(self, queue, returns, gone=False):
        super().__init__(queue)
        self.returns = returns
        self.gone = gone

    def _run(self, command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    def _run_ssh(self, name, worker, script, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("test\n")
        if "git clone" not in script:
            return 0
        return self.returns[worker]

    def node_is_gone(self, name):
        return self.gone


@pytest.mark.parametrize(
    "returns,gone,outcome",
    [([0, 0], False, "SUCCEEDED"), ([0, 1], False, "TASK_FAILED"), ([0, 255], False, "INFRA_ERROR"), ([0, 1], True, "PREEMPTED")],
)
def test_multiworker_outcome_classification(tmp_path, returns, gone, outcome):
    queue = load_queue(write_queue(tmp_path))
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "run.sh").write_text("echo ok\n")
    task = {
        "source": {"repo": "https://example.invalid/repo.git", "ref": "main"},
        "environment": {},
        "run": {"script": "run.sh", "args": [], "workers": "all"},
    }
    result = TaskRuntime(queue, returns, gone).run_task(
        name="tpu", job_id="job", attempt=1, task=task,
        snapshot_dir=snapshot, log_dir=tmp_path / "logs",
    )
    assert result.outcome == outcome
