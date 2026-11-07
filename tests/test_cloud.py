import json
import shlex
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
    bucket_region_check_script,
    stale_tpu_host_aliases,
    tpu_region,
)
from jobman.config import load_queue
from tests.test_config import write_queue


def run_bucket_region_check(tmp_path, *, output="", returncode=0, project_args=()):
    """Run the TPU-side region check against a fake gcloud on PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    gcloud = bin_dir / "gcloud"
    gcloud.write_text(
        "#!/bin/bash\n"
        f'printf "%s\\n" "$*" > {tmp_path / "gcloud-args"}\n'
        f"printf '%s\\n' {json.dumps(output)}\n"
        f"exit {returncode}\n"
    )
    gcloud.chmod(0o755)
    script = (
        "set -euo pipefail\n"
        + bucket_region_check_script("test_bucket", "us-central1-a", list(project_args))
        + "check_bucket_region || exit 2\necho REGION_OK\n"
    )
    result = subprocess.run(
        ["bash"], input=script, text=True, capture_output=True,
        env={"PATH": f"{bin_dir}:/usr/bin:/bin"},
    )
    return result, (tmp_path / "gcloud-args").read_text()


@pytest.mark.parametrize("output", ["US-CENTRAL1|region|", "US-CENTRAL1||region"])
def test_tpu_bucket_check_accepts_exact_regional_match(tmp_path, output):
    result, args = run_bucket_region_check(tmp_path, output=output)
    assert result.returncode == 0
    assert result.stdout.strip() == "REGION_OK"
    assert "storage buckets describe gs://test_bucket" in args


@pytest.mark.parametrize(
    "output,reason",
    [
        ("US|multi-region|", "must be regional; locationType is multi-region"),
        ("US-EAST1|region|", "is in us-east1, but TPU zone us-central1-a is in us-central1"),
        ("||", "must be regional; locationType is missing"),
    ],
)
def test_tpu_bucket_check_rejects_anything_but_exact_regional_match(tmp_path, output, reason):
    result, _args = run_bucket_region_check(tmp_path, output=output)
    assert result.returncode == 2
    assert reason in result.stdout
    assert "REGION_OK" not in result.stdout


def test_tpu_bucket_check_lookup_failure_is_fail_closed(tmp_path):
    result, _args = run_bucket_region_check(tmp_path, returncode=1)
    assert result.returncode == 2
    assert "could not read region metadata for gs://test_bucket" in result.stdout


def test_tpu_bucket_check_passes_project(tmp_path):
    _result, args = run_bucket_region_check(
        tmp_path, output="US-CENTRAL1|region|", project_args=["--project", "vision-mix"]
    )
    assert "--project vision-mix" in args


def test_controller_makes_no_cloud_storage_call_during_prepare(tmp_path):
    queue = load_queue(write_queue(tmp_path, bootstrap=[]))
    local_commands = []

    class CaptureRuntime(CloudRuntime):
        def _run_ssh(self, name, worker, script, log):
            return 0

        def _run(self, command, **kwargs):
            local_commands.append(command)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    CaptureRuntime(queue).prepare("tpu", tmp_path / "logs")
    assert not [command for command in local_commands if "storage" in command]


def test_tpu_zone_region_supports_standard_and_ai_zones():
    assert tpu_region("us-central1-a") == "us-central1"
    assert tpu_region("us-central1-ai1a") == "us-central1"
    with pytest.raises(PermanentCloudError):
        tpu_region("global")


def test_provisioning_can_be_cancelled_without_cloud_mutation(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    with pytest.raises(ProvisionCancelled):
        CloudRuntime(queue).ensure_ready("tpu", deadline=10**20, should_stop=lambda: True)


@pytest.mark.parametrize("state", ["WAITING_FOR_RESOURCES", "SUSPENDED", "FAILED"])
def test_queued_resource_state_reads_nested_gcp_state(tmp_path, state):
    runtime = CloudRuntime(load_queue(write_queue(tmp_path)))
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=f"{state}\n", stderr="")

    runtime._run = run

    assert runtime._qr_state("tpu") == state
    assert "--format=value(state.state)" in commands[0]


class DeleteRuntime(CloudRuntime):
    def __init__(self, queue, vm_states, qr_states, failures=None):
        super().__init__(queue)
        self.vm_states = iter(vm_states)
        self.qr_states = iter(qr_states)
        self.failures = failures or {}
        self.deleted = []

    def _vm_state(self, name):
        return next(self.vm_states)

    def _qr_state(self, name):
        return next(self.qr_states)

    def _run(self, command, **kwargs):
        kind = "vm" if "tpu-vm" in command else "qr"
        assert "delete" in command
        self.deleted.append(kind)
        error = self.failures.get(kind, "")
        return subprocess.CompletedProcess(command, int(bool(error)), stdout="", stderr=error)


def test_delete_reconciles_failed_creation_and_still_cleans_queued_resource(tmp_path):
    runtime = DeleteRuntime(
        load_queue(write_queue(tmp_path)),
        ["CREATING", "NOT_FOUND"], ["FAILED", "NOT_FOUND"],
        {"vm": "Operation was aborted since resource creation failed"},
    )
    runtime.delete("tpu")
    assert runtime.deleted == ["vm", "qr"]


def test_delete_already_absent_is_idempotent(tmp_path):
    runtime = DeleteRuntime(
        load_queue(write_queue(tmp_path)),
        ["NOT_FOUND", "NOT_FOUND"], ["NOT_FOUND", "NOT_FOUND"],
    )
    runtime.delete("tpu")
    assert runtime.deleted == []


@pytest.mark.parametrize("remaining", ["CREATING", "PREEMPTED", "UNKNOWN"])
@pytest.mark.parametrize("kind", ["vm", "qr"])
@pytest.mark.parametrize("delete_error", ["", "NOT_FOUND", "Operation was aborted since resource creation failed"])
def test_delete_requires_confirmed_absence_of_both_resources(tmp_path, remaining, kind, delete_error):
    runtime = DeleteRuntime(
        load_queue(write_queue(tmp_path)),
        ["CREATING", remaining if kind == "vm" else "NOT_FOUND"],
        ["FAILED", remaining if kind == "qr" else "NOT_FOUND"],
        {"vm": delete_error, "qr": delete_error},
    )
    with pytest.raises(CloudError, match="cleanup incomplete"):
        runtime.delete("tpu")


@pytest.mark.parametrize("kind", ["vm", "qr"])
def test_delete_permission_failure_remains_permanent(tmp_path, kind):
    runtime = DeleteRuntime(
        load_queue(write_queue(tmp_path)), ["CREATING"], ["FAILED"],
        {kind: "PERMISSION_DENIED"},
    )
    with pytest.raises(PermanentCloudError, match="PERMISSION_DENIED"):
        runtime.delete("tpu")


def test_delete_state_lookup_permission_failure_is_not_swallowed(tmp_path):
    runtime = DeleteRuntime(load_queue(write_queue(tmp_path)), [], [])

    def denied(name):
        raise PermanentCloudError("PERMISSION_DENIED")

    runtime._vm_state = denied
    with pytest.raises(PermanentCloudError):
        runtime.delete("tpu")
    assert runtime.deleted == []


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
    assert "check_bucket_region || exit 2" in mount_script
    assert mount_script.index("check_bucket_region || exit 2") < mount_script.index("check_source\n")
    assert mount_script.index("check_bucket_region || exit 2") < mount_script.index("gcsfuse --implicit-dirs")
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


@pytest.mark.parametrize("accelerator,workers", [("v5p-16", 2), ("v6e-32", 8)])
def test_bootstrap_receives_queue_and_runtime_environment(tmp_path, accelerator, workers):
    queue = load_queue(write_queue(tmp_path, tpu={
        "zone": "us-east5-b", "accelerator": accelerator,
        "runtime_version": "test-runtime", "spot": True,
    }))

    class CaptureBootstrapRuntime(CloudRuntime):
        def __init__(self, loaded):
            super().__init__(loaded)
            self.bootstrap_scripts = []

        def _run(self, command, **kwargs):
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        def _run_ssh(self, name, worker, script, log):
            if "gcsfuse --implicit-dirs" not in script:
                self.bootstrap_scripts.append(script)
            return 0

    runtime = CaptureBootstrapRuntime(queue)
    runtime.prepare("test-tpu", tmp_path / "logs")

    assert len(runtime.bootstrap_scripts) == workers
    for script in runtime.bootstrap_scripts:
        assert "export LITERAL='${VENV}'" in script
        assert "export TPU_NAME=test-tpu" in script
        assert "export TPU_ZONE=us-east5-b" in script
        assert f"export TPU_WORKER_COUNT={workers}" in script
        assert "export BUCKET_MOUNT=/home/test/bucket" in script
        assert "export JOBMAN_QUEUE_NAME=test-queue" in script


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
        self.scripts = []

    def _run(self, command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    def _run_ssh(self, name, worker, script, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("test\n")
        if "\nbash " not in script:
            return 0
        assert "worker-%d.log" % worker in script and "tail -c 65536" in script  # output stays on the TPU
        tokens = shlex.split(script)
        self.scripts.append(tokens[tokens.index("-c") + 1])  # the job script inside bash -c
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


def test_remote_task_receives_authoritative_queue_name(tmp_path):
    queue = load_queue(write_queue(tmp_path))
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "run.sh").write_text("echo ok\n")
    task = {
        "source": {"repo": "https://example.invalid/repo.git", "ref": "main"},
        "environment": {},
        "run": {"script": "run.sh", "args": [], "workers": [0]},
    }
    runtime = TaskRuntime(queue, [0, 0])

    runtime.run_task(
        name="test-jobman-queue-1", job_id="job", attempt=1, task=task,
        snapshot_dir=snapshot, log_dir=tmp_path / "logs",
    )

    assert f"export JOBMAN_QUEUE_NAME={queue.config.name}" in runtime.scripts[0]


def test_job_output_stays_on_tpu_and_only_tail_returns(tmp_path):
    remote_log = tmp_path / "attempt-1" / "worker-0.log"
    script = "python3 -c 'print(\"x\" * 200000)'\necho last-line\nexit 3"
    result = subprocess.run(["bash", "-c", CloudRuntime._output_on_tpu(script, str(remote_log))],
                            capture_output=True, text=True)
    assert result.returncode == 3
    assert remote_log.stat().st_size > 200000
    assert len(result.stdout) < CloudRuntime._OUTPUT_TAIL_BYTES + 200
    assert result.stdout.rstrip().endswith("last-line")


def test_dropped_ssh_channel_kills_the_job(tmp_path):
    class Fast(CloudRuntime):
        _KEEPALIVE_SECONDS = 1
        _KILL_GRACE_SECONDS = 1

    pid_file = tmp_path / "job.pid"
    script = f"echo $$ > {pid_file}\nsleep 60"
    wrapper = subprocess.Popen(["bash", "-c", Fast._output_on_tpu(script, str(tmp_path / "w" / "worker-0.log"))],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert wrapper.stdout.read(1) == b"."  # first keepalive byte
    wrapper.stdout.close()  # the SSH channel goes away
    assert wrapper.wait(timeout=15) == 255
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while Path(f"/proc/{pid}").exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not Path(f"/proc/{pid}").exists()


def test_cloud_call_timeout_reports_failure_instead_of_hanging(tmp_path):
    runtime = CloudRuntime(load_queue(write_queue(tmp_path)))
    started = time.monotonic()
    result = runtime._run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5)
    assert result.returncode == 124 and time.monotonic() - started < 5


def test_failed_listing_is_cached_and_watchdog_rate_limits_exact_checks(tmp_path, monkeypatch):
    runtime = CloudRuntime(load_queue(write_queue(tmp_path)))
    runtime.zone_listing_dir = tmp_path / "zone-listings"
    listings, described = [], []

    def failing_listing():
        listings.append(1)
        raise CloudError("429 quota")

    monkeypatch.setattr(runtime, "_list_zone_states", failing_listing)
    monkeypatch.setattr(runtime, "resource_states", lambda name: pytest.fail("watchdog must not fall back to describes"))
    monkeypatch.setattr(runtime, "node_is_gone", lambda name: described.append(name) or False)
    assert runtime.listed_resource_states("tpu", runtime.zone_listing_dir, fallback=False) == ("UNKNOWN", "UNKNOWN")
    assert runtime._watchdog_node_gone("tpu") is False
    assert runtime._watchdog_node_gone("tpu") is False
    assert len(listings) == 1  # the failure is cached for the other callers
    assert described == ["tpu"]  # one exact check, then none until _WATCHDOG_EXACT_SECONDS pass


def test_ssh_watchdog_reads_shared_listing_and_confirms_with_describe(tmp_path, monkeypatch):
    runtime = CloudRuntime(load_queue(write_queue(tmp_path)))
    runtime.zone_listing_dir = tmp_path / "zone-listings"
    listed, described = [], []
    state = {"vm": "READY"}

    def listing(name, cache_dir, *, max_age, fallback=True):
        listed.append((name, cache_dir, max_age))
        return state["vm"], "ACTIVE"

    monkeypatch.setattr(runtime, "listed_resource_states", listing)
    monkeypatch.setattr(runtime, "node_is_gone", lambda name: described.append(name) or True)
    assert runtime._watchdog_node_gone("tpu") is False and described == []
    state["vm"] = "PREEMPTED"
    assert runtime._watchdog_node_gone("tpu") is True and described == ["tpu"]
    assert listed[0][1] == tmp_path / "zone-listings"


@pytest.mark.parametrize("returncode,outcome", [(0, "SUCCEEDED"), (1, "TASK_FAILED"), (255, "INFRA_ERROR")])
def test_preinstalled_task_runs_script_without_git_or_removal(tmp_path, returncode, outcome):
    queue = load_queue(write_queue(tmp_path))
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "run.sh").write_text("echo runtime-check\n")
    task = {"source": {"mode": "preinstalled"}, "environment": {},
            "run": {"script": "run.sh", "args": ["arg with spaces"], "workers": [0]}}
    runtime = TaskRuntime(queue, [returncode, 0])
    result = runtime.run_task(name="tpu", job_id="job", attempt=1, task=task,
        snapshot_dir=snapshot, log_dir=tmp_path / "logs")
    assert result.outcome == outcome
    script = runtime.scripts[0]
    assert "git " not in script and "rm -rf" not in script
    assert "bash /home/test/.local/state/jobman/jobs/job/attempt-1/run.sh 'arg with spaces'" in script
