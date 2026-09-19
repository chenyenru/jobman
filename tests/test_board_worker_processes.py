import hashlib
import os
from pathlib import Path

import pytest

from jobman import board_probe
from jobman.board_observations import begin_worker_observation


@pytest.fixture
def process_table(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    proc.mkdir()
    boot = proc / "sys/kernel/random"
    boot.mkdir(parents=True)
    (boot / "boot_id").write_text("boot")
    expected_links = {}

    def add(pid, args, executable, parent=1):
        folder = proc / str(pid)
        folder.mkdir()
        fields = ["S", str(parent)] + ["0"] * 17 + ["123"]
        (folder / "stat").write_text(f"{pid} (mock) " + " ".join(fields))
        (folder / "cmdline").write_bytes(("\0".join(args) + "\0").encode())
        (folder / "exe").symlink_to(executable)
        return folder

    def holder(pid, *, code=b"while true; do sleep 300; done", parent=1, filesystem="ext4"):
        expected = f"/home/test/.local/state/jobman/jobs/test-j-123/attempt-1/run.sh"
        folder = add(pid, ["bash", expected], "/usr/bin/bash", parent)
        (folder / "fd").mkdir()
        (folder / "fdinfo").mkdir()
        target = tmp_path / f"holder-{pid}.sh"
        target.write_bytes(code)
        (folder / "fd/255").symlink_to(target)
        expected_links[str(folder / "fd/255")] = expected
        (folder / "fdinfo/255").write_text("pos: 0\nmnt_id: 42\nino: 10\n")
        (folder / "mountinfo").write_text(f"42 1 8:1 / / rw - {filesystem} /dev/test rw\n")
        return expected, hashlib.sha256(code).hexdigest()

    add(os.getpid(), ["python3", "-c", "self"], "/usr/bin/python3")
    real_path, real_readlink = Path, os.readlink
    monkeypatch.setattr(board_probe, "Path", lambda value: proc / str(value)[6:]
        if str(value).startswith("/proc/") else proc if str(value) == "/proc" else real_path(value))
    monkeypatch.setattr(os, "readlink", lambda path, *a, **k: expected_links.get(str(path))
                        or real_readlink(path, *a, **k))
    monkeypatch.setattr(board_probe, "device_pids", lambda *args: [])

    def run(hashes=()):
        return board_probe._worker_probe(dict(index=0, family="vfio", devices_expected=8,
                                               capacity_script_sha256=list(hashes)))
    return add, holder, run


def test_real_literal_sleep_is_idle_but_a_spoofed_name_is_unknown(process_table):
    add, holder, run = process_table
    add(999901, ["sleep", "300"], "/usr/bin/sleep")
    assert run()["device_idle"] is True
    add(999902, ["sleep", "300"], "/home/test/training-binary")
    result = run()
    assert result["device_idle"] is False
    assert result["processes"] == [
        {"pid": 999902, "executable": "/home/test/training-binary"}
    ]


def test_unknown_cpu_only_binary_is_not_idle(process_table):
    add, holder, run = process_table
    add(999903, ["my-runner", "--prepare"], "/home/test/my-runner")
    assert run()["device_idle"] is False


def test_known_holder_uses_open_inode_hash_and_exact_final_parent_command(process_table):
    add, holder, run = process_table
    path, digest = holder(999904, parent=999905)
    root = path.rsplit("/", 1)[0]
    body = f"set -euo pipefail\nmkdir -p {root}\nmkdir -p {root}/source\ncd {root}/source\nexport X=value\nbash {path}"
    add(999905, ["bash", "-lc", body], "/usr/bin/bash")
    assert run()["device_idle"] is False
    assert run([digest])["device_idle"] is True


def test_script_name_or_bucket_mount_never_substitutes_for_positive_hash(process_table):
    add, holder, run = process_table
    path, digest = holder(999906, filesystem="fuse.gcsfuse")
    assert run([digest])["device_idle"] is False


def test_holder_parent_with_following_workload_is_not_ignored(process_table):
    add, holder, run = process_table
    path, digest = holder(999907, parent=999908)
    add(999908, ["bash", "-lc", "bash " + path + "\npython train.py"], "/usr/bin/bash")
    assert run([digest])["device_idle"] is False


def test_distro_system_service_is_distinct_from_same_named_user_binary(process_table):
    add, holder, run = process_table
    add(999909, ["sshd"], "/usr/sbin/sshd")
    assert run()["device_idle"] is True
    add(999910, ["sshd"], "/home/test/sshd")
    assert run()["device_idle"] is False


def test_pending_write_failure_does_not_allow_worker_probe_to_start(tmp_path, monkeypatch):
    from jobman import board_observations
    from tests.test_board_observations import Database, resource
    database = Database(tmp_path)
    monkeypatch.setattr(board_observations, "publish_worker_observations", lambda *a, **k: False)
    assert begin_worker_observation(database, resource(database), workers_expected=1, indexes=[0]) is None


def test_holder_parent_arbitrary_trap_is_not_a_verified_capacity_wrapper(process_table):
    add, holder, run = process_table
    path, digest = holder(999911, parent=999912)
    add(999912, ["bash", "-lc", "trap 'python train.py' CHLD\nbash " + path], "/usr/bin/bash")
    assert run([digest])["device_idle"] is False


def test_noninteractive_shell_with_stdin_script_is_not_assumed_idle(process_table):
    add, holder, run = process_table
    add(999913, ["bash"], "/usr/bin/bash")
    assert run()["device_idle"] is False
