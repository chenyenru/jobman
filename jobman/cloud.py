from __future__ import annotations

import concurrent.futures
import json
import os
import re
import signal
import shlex
import subprocess
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from jobman.config import LoadedQueue, infer_num_workers


class CloudError(RuntimeError):
    pass


class PermanentCloudError(CloudError):
    pass


class ProvisionTimeout(CloudError):
    pass


class ProvisionCancelled(CloudError):
    pass


_STALE_TPU_HOST_KEY_RE = re.compile(
    r'ssh-keygen -f "[^"]*/google_compute_known_hosts" -R '
    r'"(?P<alias>tpu\.[A-Za-z0-9._+\-]+)"'
)


def stale_tpu_host_aliases(text: str) -> tuple[str, ...]:
    """Extract only gcloud's exact stale TPU host aliases from SSH output."""
    return tuple(sorted({
        match.group("alias")
        for match in _STALE_TPU_HOST_KEY_RE.finditer(text)
    }))


@dataclass(frozen=True)
class WorkerResult:
    worker: int
    returncode: int
    kind: str
    log: str


@dataclass(frozen=True)
class TaskResult:
    outcome: str
    detail: str
    workers: dict[int, dict]


def tpu_region(zone: str) -> str:
    match = re.fullmatch(r"(?P<region>.+)-(?:[a-z]|ai[0-9]+[a-z])", zone.lower())
    if not match:
        raise PermanentCloudError(f"cannot derive region from TPU zone {zone!r}")
    return match.group("region")


def bucket_region_check_script(bucket: str, zone: str, project_args: list[str]) -> str:
    """Shell that a TPU worker runs to require an exact regional bucket match.

    The lookup runs on the TPU so the controller itself never calls Cloud
    Storage. The function returns nonzero, after printing the reason, unless
    the bucket is regional and in the TPU zone's region.
    """
    project = " ".join(shlex.quote(arg) for arg in project_args)
    return f"""
check_bucket_region() {{
  local bucket={shlex.quote(bucket)} tpu_zone={shlex.quote(zone)} expected_region={shlex.quote(tpu_region(zone))}
  local metadata location type_snake type_camel location_type
  if ! metadata="$(gcloud storage buckets describe "gs://$bucket" {project} \\
      --format='value[separator="|"](location,location_type,locationType)')"; then
    echo "could not read region metadata for gs://$bucket"
    return 1
  fi
  IFS='|' read -r location type_snake type_camel <<<"$metadata"
  location="${{location,,}}"
  location_type="${{type_snake:-$type_camel}}"
  location_type="${{location_type,,}}"
  if [ "$location_type" != region ]; then
    echo "bucket gs://$bucket must be regional; locationType is ${{location_type:-missing}}"
    return 1
  fi
  if [ "$location" != "$expected_region" ]; then
    echo "bucket gs://$bucket is in ${{location:-an unknown location}}, but TPU zone $tpu_zone is in $expected_region"
    return 1
  fi
}}
"""


class CloudRuntime:
    _SSH_STATE_POLL_SECONDS = 30
    _SSH_TERMINATE_GRACE_SECONDS = 5
    # A job's output stays in a log on the TPU; only this much of its tail crosses the network (egress is billed).
    _OUTPUT_TAIL_BYTES = 65536
    # The wrapper writes one byte this often; when the SSH channel is gone the write fails and the job is killed, as a
    # streamed print used to do. Without it a job whose SSH dropped keeps the TPU busy while its retry starts.
    _KEEPALIVE_SECONDS = 30
    _KILL_GRACE_SECONDS = 10
    # Set by the supervisor: the SSH watchdog then shares one cached zone listing instead of a describe per worker.
    zone_listing_dir: Path | None = None
    _ZONE_LISTING_MAX_AGE = 60
    _LISTING_FAILURE_TTL = 30  # a failed listing is cached this long, so waiters don't each retry it
    _WATCHDOG_EXACT_SECONDS = 300  # while listing fails, the watchdog's exact describes per TPU are at most this often
    _CLOUD_CALL_TIMEOUT = 60
    _PERMANENT_MARKERS = (
        "permission_denied",
        "permission denied",
        "unauthenticated",
        "invalid_argument",
        "invalid argument",
        "does not have permission",
    )

    def __init__(self, queue: LoadedQueue):
        self.queue = queue
        self.config = queue.config
        self.num_workers = infer_num_workers(self.config.tpu.accelerator)
        self._watchdog_exact_at: dict[str, float] = {}

    def _project_args(self) -> list[str]:
        return ["--project", self.config.tpu.project] if self.config.tpu.project else []

    def _run(self, command: list[str], *, check: bool = False, stdout=None, stderr=None,
             timeout: float | None = None) -> subprocess.CompletedProcess:
        try:
            result = subprocess.run(
                command,
                text=True,
                stdout=stdout if stdout is not None else subprocess.PIPE,
                stderr=stderr if stderr is not None else subprocess.PIPE,
                check=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            # A hung call must not hold callers (or a shared listing lock) indefinitely; report it as a failed call.
            result = subprocess.CompletedProcess(command, 124, stdout="", stderr=f"timed out after {timeout} s")
        if check and result.returncode:
            detail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()
            lowered = detail.lower()
            error_type = PermanentCloudError if any(marker in lowered for marker in self._PERMANENT_MARKERS) else CloudError
            raise error_type(f"command failed ({result.returncode}): {' '.join(command)}\n{detail}")
        return result

    def _vm_state(self, name: str) -> str:
        result = self._run(
            [
                "gcloud", "alpha", "compute", "tpus", "tpu-vm", "describe", name,
                "--zone", self.config.tpu.zone, "--format=value(state)", *self._project_args(),
            ],
            timeout=self._CLOUD_CALL_TIMEOUT,
        )
        if result.returncode:
            text = ((result.stderr or "") + (result.stdout or "")).lower()
            if "not_found" in text or "was not found" in text:
                return "NOT_FOUND"
            if any(marker in text for marker in self._PERMANENT_MARKERS):
                raise PermanentCloudError(text.strip())
            return "UNKNOWN"
        return (result.stdout or "").strip().upper() or "NOT_FOUND"

    def _qr_state(self, name: str) -> str:
        result = self._run(
            [
                "gcloud", "compute", "tpus", "queued-resources", "describe", name,
                "--zone", self.config.tpu.zone, "--format=value(state.state)", *self._project_args(),
            ],
            timeout=self._CLOUD_CALL_TIMEOUT,
        )
        if result.returncode:
            text = ((result.stderr or "") + (result.stdout or "")).lower()
            if "not_found" in text or "was not found" in text:
                return "NOT_FOUND"
            if any(marker in text for marker in self._PERMANENT_MARKERS):
                raise PermanentCloudError(text.strip())
            return "UNKNOWN"
        return (result.stdout or "").strip().upper() or "NOT_FOUND"

    def _list_zone_states(self) -> dict:
        """One VM list and one queued-resource list for this queue's zone."""
        listings = {}
        for key, command, path in (
            ("vm", ["gcloud", "compute", "tpus", "tpu-vm", "list"], ("state",)),
            ("qr", ["gcloud", "compute", "tpus", "queued-resources", "list"], ("state", "state")),
        ):
            result = self._run([
                *command, "--zone", self.config.tpu.zone,
                "--format=json(name,state)" if key == "vm" else "--format=json(name,state.state)",
                *self._project_args(),
            ], timeout=self._CLOUD_CALL_TIMEOUT)
            if result.returncode:
                raise CloudError(((result.stderr or "") + (result.stdout or "")).strip() or "zone list failed")
            states = {}
            for item in json.loads(result.stdout or "[]"):
                value = item
                for part in path:
                    value = (value or {}).get(part)
                states[str(item["name"]).rsplit("/", 1)[-1]] = str(value or "").strip().upper() or "UNKNOWN"
            listings[key] = states
        return listings

    def listed_resource_states(self, name: str, cache_dir: Path, *, max_age: float = 20,
                               fallback: bool = True) -> tuple[str, str]:
        """Monitoring-only VM/queued-resource states from a shared zone listing.

        Every supervisor process in the same project and zone shares one cached
        listing (refreshed under a file lock), instead of a describe pair per
        slot. A name absent from a successful listing is NOT_FOUND, as describe
        would report. A failed listing is cached for _LISTING_FAILURE_TTL so
        waiters don't each retry it; then fall back to the exact describe pair,
        or with fallback=False return UNKNOWN for both.
        Lifecycle decisions (create, delete, readiness) keep using describes.
        """
        import fcntl

        cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        key = re.sub(r"[^A-Za-z0-9._-]", "_", f"{self.config.tpu.project or 'default'}_{self.config.tpu.zone}")
        path = cache_dir / f"{key}.json"
        try:
            with (cache_dir / f"{key}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    cached = json.loads(path.read_text())
                except (OSError, ValueError):
                    cached = None
                ttl = self._LISTING_FAILURE_TTL if isinstance(cached, dict) and cached.get("error") else max_age
                if not isinstance(cached, dict) or not 0 <= time.time() - cached.get("observed_at", 0) <= ttl:
                    try:
                        cached = {"observed_at": time.time(), **self._list_zone_states()}
                    except CloudError as exc:
                        cached = {"observed_at": time.time(), "error": str(exc)[-500:]}
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(cached))
                    tmp.replace(path)
            if cached.get("error"):
                raise CloudError(cached["error"])
            return cached["vm"].get(name, "NOT_FOUND"), cached["qr"].get(name, "NOT_FOUND")
        except (CloudError, OSError, ValueError, KeyError, TypeError, AttributeError):
            return self.resource_states(name) if fallback else ("UNKNOWN", "UNKNOWN")

    def node_is_gone(self, name: str) -> bool:
        vm = self._vm_state(name)
        if vm in {"PREEMPTED", "TERMINATED", "STOPPED", "SUSPENDED", "NOT_FOUND"}:
            qr = self._qr_state(name)
            return qr in {"FAILED", "SUSPENDED", "NOT_FOUND"} or vm != "NOT_FOUND"
        return False

    def node_is_ready(self, name: str) -> bool:
        """Return whether the TPU VM is currently able to accept work."""
        return self._vm_state(name) in {"READY", "ACTIVE"}

    def resource_states(self, name: str) -> tuple[str, str]:
        """Return fresh TPU VM and queued-resource control-plane states."""
        return self._vm_state(name), self._qr_state(name)

    def ensure_ready(self, name: str, *, deadline: float, poll_interval: float = 30, should_stop=None) -> None:
        while time.time() < deadline:
            if should_stop and should_stop():
                raise ProvisionCancelled(f"TPU provisioning for {name} was cancelled because the queue is stopping")
            vm = self._vm_state(name)
            if vm in {"READY", "ACTIVE"}:
                return
            qr = self._qr_state(name)
            if qr in {"FAILED", "SUSPENDED"} or vm in {"PREEMPTED", "TERMINATED", "STOPPED", "SUSPENDED"}:
                self.delete(name)
                vm = qr = "NOT_FOUND"
            if vm == "NOT_FOUND" and qr == "NOT_FOUND":
                command = [
                    "gcloud", "compute", "tpus", "queued-resources", "create", name,
                    "--node-id", name,
                    "--zone", self.config.tpu.zone,
                    "--accelerator-type", self.config.tpu.accelerator,
                    "--runtime-version", self.config.tpu.runtime_version,
                    "--quiet",
                    *self._project_args(),
                ]
                if self.config.tpu.spot:
                    command.append("--spot")
                result = self._run(command)
                if result.returncode:
                    detail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()
                    lowered = detail.lower()
                    if "already_exists" not in lowered:
                        error_type = PermanentCloudError if any(
                            marker in lowered for marker in self._PERMANENT_MARKERS
                        ) else CloudError
                        raise error_type(detail or "queued-resource creation failed")
            time.sleep(min(poll_interval, max(0, deadline - time.time())))
        raise ProvisionTimeout(f"TPU {name} was not ready before the job retry deadline")

    def request_capacity(self, name: str) -> None:
        """Create one exactly-absent queued resource without waiting or cleanup."""
        vm, qr = self.resource_states(name)
        if (vm, qr) != ("NOT_FOUND", "NOT_FOUND"):
            raise CloudError(
                f"refusing capacity request for {name}: VM={vm}, queued-resource={qr}"
            )
        command = [
            "gcloud", "compute", "tpus", "queued-resources", "create", name,
            "--node-id", name, "--zone", self.config.tpu.zone,
            "--accelerator-type", self.config.tpu.accelerator,
            "--runtime-version", self.config.tpu.runtime_version,
            "--quiet", *self._project_args(),
        ]
        if self.config.tpu.spot:
            command.append("--spot")
        result = self._run(command)
        if result.returncode:
            detail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()
            lowered = detail.lower()
            error_type = PermanentCloudError if any(
                marker in lowered for marker in self._PERMANENT_MARKERS
            ) else CloudError
            raise error_type(detail or "queued-resource creation failed")

    def delete(self, name: str) -> None:
        """Reconcile both resources; a failed operation is not proof of presence.

        In particular, a VM delete can abort after failed creation even though
        the VM disappears. Still clean up the queued resource, then require
        fresh NOT_FOUND observations for both before releasing the slot.
        """
        commands = [
            [
                "gcloud", "alpha", "compute", "tpus", "tpu-vm", "delete", name,
                "--zone", self.config.tpu.zone, "--quiet", *self._project_args(),
            ],
            [
                "gcloud", "compute", "tpus", "queued-resources", "delete", name,
                "--zone", self.config.tpu.zone, "--quiet", *self._project_args(),
            ],
        ]
        errors = []
        for command, state in zip(commands, (self._vm_state, self._qr_state)):
            if state(name) == "NOT_FOUND":
                continue
            result = self._run(command)
            if result.returncode:
                detail = ((result.stderr or "") + (result.stdout or "")).strip()
                lowered = detail.lower()
                if any(marker in lowered for marker in self._PERMANENT_MARKERS):
                    raise PermanentCloudError(detail)
                errors.append(detail or f"could not delete TPU resource {name}")
        vm, qr = self._vm_state(name), self._qr_state(name)
        if vm != "NOT_FOUND" or qr != "NOT_FOUND":
            detail = "; ".join(errors)
            raise CloudError(
                f"cleanup incomplete for {name}: VM={vm}, queued-resource={qr}"
                + (f"; {detail}" if detail else "")
            )

    def _ssh_command(self, name: str, worker: int, script: str) -> list[str]:
        command = [
            "gcloud", "alpha", "compute", "tpus", "tpu-vm", "ssh",
            f"{self.config.remote.user}@{name}",
            "--zone", self.config.tpu.zone,
            f"--worker={worker}",
            "--quiet",
            "--command", f"bash -lc {shlex.quote(script)}",
            *self._project_args(),
        ]
        if self.config.remote.ssh_key:
            key = str(Path(self.config.remote.ssh_key).expanduser())
            command.extend(["--ssh-flag=-i", f"--ssh-flag={key}"])
        return command

    def _scp_command(self, name: str, worker: int, source: Path, destination: str) -> list[str]:
        command = [
            "gcloud", "alpha", "compute", "tpus", "tpu-vm", "scp", str(source),
            f"{self.config.remote.user}@{name}:{destination}",
            "--zone", self.config.tpu.zone,
            f"--worker={worker}",
            "--quiet",
            *self._project_args(),
        ]
        if self.config.remote.ssh_key:
            key = str(Path(self.config.remote.ssh_key).expanduser())
            command.extend(["--scp-flag=-i", f"--scp-flag={key}"])
        return command

    @classmethod
    def _terminate_process_group(cls, process: subprocess.Popen) -> None:
        """Stop gcloud and the SSH child it created for a vanished TPU."""
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=cls._SSH_TERMINATE_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    def _run_ssh_once(self, name: str, worker: int, script: str, log: Path) -> int:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as output:
            process = subprocess.Popen(
                self._ssh_command(name, worker, script),
                stdout=output,
                stderr=output,
                start_new_session=True,
            )
            while True:
                try:
                    return process.wait(timeout=self._SSH_STATE_POLL_SECONDS)
                except subprocess.TimeoutExpired:
                    if not self._watchdog_node_gone(name):
                        continue
                    returncode = process.poll()
                    if returncode is not None:
                        return returncode
                    output.write(
                        b"\n[jobman] TPU control plane reports a terminal state; "
                        b"stopping gcloud SSH so the job can be requeued\n"
                    )
                    output.flush()
                    self._terminate_process_group(process)
                    return 255

    def _watchdog_node_gone(self, name: str) -> bool:
        """node_is_gone for an open SSH session: the shared zone listing first, exact describes only to confirm.

        While listing fails, exact describes run at most every _WATCHDOG_EXACT_SECONDS per TPU instead of every poll
        from every worker (a throttled API would otherwise get several calls per session per poll).
        """
        if self.zone_listing_dir is not None:
            vm, _request = self.listed_resource_states(name, self.zone_listing_dir, max_age=self._ZONE_LISTING_MAX_AGE,
                                                       fallback=False)
            if vm == "UNKNOWN":
                if time.time() - self._watchdog_exact_at.get(name, 0) < self._WATCHDOG_EXACT_SECONDS:
                    return False
                self._watchdog_exact_at[name] = time.time()
            elif vm not in {"PREEMPTED", "TERMINATED", "STOPPED", "SUSPENDED", "NOT_FOUND"}:
                return False
        return self.node_is_gone(name)

    @classmethod
    def _output_on_tpu(cls, script: str, remote_log: str) -> str:
        """Run script with its output in remote_log on the TPU; send back only the last _OUTPUT_TAIL_BYTES.

        The job runs in its own process group. Every _KEEPALIVE_SECONDS one byte goes to the SSH channel; when that
        write fails (the channel is gone) the group is killed and the wrapper exits 255, so a dropped SSH session
        never leaves the job running on a TPU that jobman will reuse.
        """
        log = shlex.quote(remote_log)
        return (f"mkdir -p {shlex.quote(str(Path(remote_log).parent))}\n"
                "trap '' PIPE\n"
                f"setsid bash -c {shlex.quote(script)} > {log} 2>&1 < /dev/null &\n"
                "job=$!\n"
                "waited=0\n"
                "while kill -0 \"$job\" 2>/dev/null; do\n"
                "  sleep 1; waited=$((waited + 1))\n"
                f"  if [ \"$waited\" -ge {cls._KEEPALIVE_SECONDS} ]; then\n"
                "    waited=0\n"
                "    if ! printf . 2>/dev/null; then\n"
                f"      kill -TERM -- \"-$job\" 2>/dev/null; sleep {cls._KILL_GRACE_SECONDS}; kill -KILL -- \"-$job\" 2>/dev/null\n"
                "      exit 255\n"
                "    fi\n"
                "  fi\n"
                "done\n"
                "wait \"$job\"; rc=$?\n"
                f"echo; echo \"[jobman] full output is on the TPU in {remote_log}; last {cls._OUTPUT_TAIL_BYTES} bytes:\"\n"
                f"tail -c {cls._OUTPUT_TAIL_BYTES} {log}\n"
                "exit $rc\n")

    def _run_ssh(self, name: str, worker: int, script: str, log: Path) -> int:
        returncode = self._run_ssh_once(name, worker, script, log)
        if (
            returncode == 255
            and not self.node_is_gone(name)
            and self._clear_stale_tpu_host_keys(log)
        ):
            with log.open("ab") as output:
                output.write(
                    b"\n[jobman] removed stale gcloud TPU host key; retrying SSH once\n"
                )
            return self._run_ssh_once(name, worker, script, log)
        return returncode

    @staticmethod
    def _clear_stale_tpu_host_keys(log: Path) -> bool:
        aliases = stale_tpu_host_aliases(log.read_text(errors="replace"))
        if not aliases:
            return False
        known_hosts = Path("~/.ssh/google_compute_known_hosts").expanduser()
        if not known_hosts.is_file():
            return False
        removed = False
        for alias in aliases:
            result = subprocess.run(
                ["ssh-keygen", "-f", str(known_hosts), "-R", alias],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if result.returncode == 0:
                removed = True
        return removed

    def prepare(self, name: str, log_dir: Path) -> None:
        mount = self.config.storage.mount
        bucket = self.config.storage.bucket
        workers = tuple(range(self.num_workers))

        def run_parallel(selected, operation):
            selected = tuple(selected)
            if not selected:
                return []
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(selected)
            ) as executor:
                # executor.map preserves worker order, so error selection stays
                # deterministic even though the operations run concurrently.
                return list(executor.map(operation, selected))

        region_check = bucket_region_check_script(
            bucket, self.config.tpu.zone, self._project_args()
        )
        mount_script = f"""
set -euo pipefail
{region_check}
check_bucket_region || exit 2
bucket={shlex.quote(bucket)}
mount_path={shlex.quote(mount)}
check_source() {{
  if mountpoint -q "$mount_path"; then
    found=0
    while read -r source fstype; do
      [ -n "$source" ] || continue
      found=1
      case "$source" in "$bucket"|"gcsfuse#$bucket") ;; *) echo "wrong mount source: $source"; return 1;; esac
      case "$fstype" in fuse.gcsfuse|fuse) ;; *) echo "wrong mount type: $fstype"; return 1;; esac
    done < <(findmnt -rn -o SOURCE,FSTYPE --mountpoint "$mount_path" 2>/dev/null || true)
    [ "$found" -eq 1 ] || {{ echo "mounted path has no discoverable source"; return 1; }}
  fi
}}
check_source
if ! mountpoint -q "$mount_path"; then
  sudo mkdir -p "$mount_path"
  if [ -n "$(find "$mount_path" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    echo "unmounted bucket path is not empty: $mount_path"
    exit 2
  fi
  sudo chown "$(id -u):$(id -g)" "$mount_path"
  if ! command -v gcsfuse >/dev/null 2>&1; then
    if ! command -v apt-get >/dev/null 2>&1; then
      echo "gcsfuse is missing and automatic installation only supports Debian/Ubuntu"
      exit 2
    fi
    wait_for_apt_locks() {{
      local attempt
      for attempt in $(seq 1 720); do
        if ! sudo fuser \
          /var/lib/dpkg/lock-frontend \
          /var/lib/dpkg/lock \
          /var/cache/apt/archives/lock \
          /var/lib/apt/lists/lock >/dev/null 2>&1; then
          return 0
        fi
        sleep 5
      done
      echo "timed out waiting for package-manager locks"
      return 1
    }}
    wait_for_apt_locks
    sudo apt-get -o DPkg::Lock::Timeout=3600 update
    sudo env DEBIAN_FRONTEND=noninteractive apt-get \
      -o DPkg::Lock::Timeout=3600 install -y curl lsb-release ca-certificates
    gcsfuse_repo="gcsfuse-$(lsb_release -c -s)"
    echo "deb [signed-by=/usr/share/keyrings/cloud.google.asc] https://packages.cloud.google.com/apt $gcsfuse_repo main" \
      | sudo tee /etc/apt/sources.list.d/gcsfuse.list >/dev/null
    curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg \
      | sudo tee /usr/share/keyrings/cloud.google.asc >/dev/null
    wait_for_apt_locks
    sudo apt-get -o DPkg::Lock::Timeout=3600 update
    wait_for_apt_locks
    sudo env DEBIAN_FRONTEND=noninteractive apt-get \
      -o DPkg::Lock::Timeout=3600 install -y gcsfuse
  fi
  command -v gcsfuse >/dev/null 2>&1 || {{ echo "gcsfuse installation failed"; exit 2; }}
  if ! gcsfuse --implicit-dirs "$bucket" "$mount_path"; then
    # Another bootstrap process may have mounted the same validated bucket
    # after the mountpoint check above. Treat that benign race as success,
    # but still fail closed unless the expected mount becomes visible.
    for _ in 1 2 3 4 5; do
      sleep 2
      mountpoint -q "$mount_path" && break
    done
    mountpoint -q "$mount_path" || exit 2
  fi
fi
check_source
mountpoint -q "$mount_path"
"""

        def mount_worker(worker):
            log = log_dir / f"prepare-worker-{worker}.log"
            return worker, self._run_ssh(name, worker, mount_script, log), log

        mount_results = run_parallel(workers, mount_worker)
        for worker, returncode, log in mount_results:
            if returncode:
                detail = (
                    f"bucket mount preparation lost worker {worker}; see {log}"
                )
                # gcloud/ssh uses 255 for transport loss.  This is an
                # infrastructure failure, not proof that the bucket or mount
                # configuration is invalid.  A Spot TPU can also disappear
                # after the remote command starts and surface another return
                # code, so confirm the control-plane state before classifying
                # the failure as permanent.
                if returncode == 255 or self.node_is_gone(name):
                    raise CloudError(detail)
                raise PermanentCloudError(
                    f"bucket region or mount validation failed on worker {worker}; see {log}"
                )

        for remote, source in zip(self.config.remote.files, self.queue.remote_sources):
            destination = remote.destination
            if destination.startswith("~/"):
                destination = f"/home/{self.config.remote.user}/{destination[2:]}"
            if not destination.startswith("/"):
                raise PermanentCloudError(f"remote file destination must be absolute or start with ~/: {destination}")

            def stage_remote_file(worker):
                parent = str(Path(destination).parent)
                log = log_dir / f"prepare-worker-{worker}.log"
                if self._run_ssh(name, worker, f"mkdir -p {shlex.quote(parent)}", log):
                    return f"could not create remote file directory on worker {worker}"
                result = self._run(self._scp_command(name, worker, source, destination))
                if result.returncode:
                    return f"could not stage {source} on worker {worker}: {result.stderr}"
                if self._run_ssh(name, worker, f"chmod {remote.mode} {shlex.quote(destination)}", log):
                    return f"could not chmod {destination} on worker {worker}"
                return None

            for error in run_parallel(workers, stage_remote_file):
                if error:
                    raise PermanentCloudError(error)

        for index, (step, source) in enumerate(zip(self.config.bootstrap, self.queue.bootstrap_scripts)):
            selected = list(range(self.num_workers)) if step.workers == "all" else step.workers
            remote_path = f"/tmp/jobman-bootstrap-{index}.sh"
            runtime_env = {
                **{key: str(value) for key, value in self.config.environment.items()},
                "TPU_NAME": name,
                "TPU_ZONE": self.config.tpu.zone,
                "TPU_WORKER_COUNT": str(self.num_workers),
                "BUCKET_MOUNT": self.config.storage.mount,
                "JOBMAN_QUEUE_NAME": self.config.name,
            }
            exports = "\n".join(
                f"export {key}={shlex.quote(value)}" for key, value in runtime_env.items()
            )

            def run_bootstrap_step(worker):
                result = self._run(self._scp_command(name, worker, source, remote_path))
                if result.returncode:
                    return worker, result.returncode, (
                        f"could not stage bootstrap script on worker {worker}: {result.stderr}"
                    )
                log = log_dir / f"bootstrap-{index}-worker-{worker}.log"
                returncode = self._run_ssh(
                    name,
                    worker,
                    f"{exports}\nchmod 0700 {remote_path}\nbash {remote_path}",
                    log,
                )
                if returncode:
                    return worker, returncode, (
                        f"bootstrap step {index} failed on worker {worker}; see {log}"
                    )
                return None

            failures = [
                failure
                for failure in run_parallel(selected, run_bootstrap_step)
                if failure
            ]
            if failures:
                # Bootstrap runs before an attempt exists.  A Spot TPU can
                # disappear while the commands are active, which gcloud SSH
                # normally reports as 255 but can also surface through another
                # command exit code.  Check the complete parallel result set so
                # a lower-numbered worker's script error cannot mask transport
                # loss on a different worker.
                transport_failure = next(
                    (failure for failure in failures if failure[1] == 255),
                    None,
                )
                if transport_failure is not None or self.node_is_gone(name):
                    worker, _returncode, detail = transport_failure or failures[0]
                    raise CloudError(
                        f"bootstrap preparation lost worker {worker}: {detail}"
                    )
                # The TPU still exists and no SSH transport was lost, so the
                # first worker-ordered error is a genuine bootstrap failure.
                raise PermanentCloudError(failures[0][2])

    def run_task(
        self,
        *,
        name: str,
        job_id: str,
        attempt: int,
        task: dict,
        snapshot_dir: Path,
        log_dir: Path,
    ) -> TaskResult:
        selected = list(range(self.num_workers)) if task["run"]["workers"] == "all" else task["run"]["workers"]
        checkpoint_source = snapshot_dir / "hf_checkpoint.json"
        if (task.get("hf_checkpoint") or {}).get("mode") == "latest":
            from jobman.hf_transfer import resolve_attempt_checkpoint
            try:
                reference = resolve_attempt_checkpoint(
                    task["hf_checkpoint"], log_dir / "checkpoint-selection.json"
                )
                checkpoint_source = log_dir / "hf_checkpoint.json"
                checkpoint_source.write_text(json.dumps(reference, sort_keys=True))
            except Exception as exc:
                return TaskResult("INFRA_ERROR", f"latest checkpoint resolution failed: {exc}", {})

        runtime_env = {
            **{key: str(value) for key, value in self.config.environment.items()},
            **{key: str(value) for key, value in task.get("environment", {}).items()},
            "JOB_ID": job_id,
            "ATTEMPT": str(attempt),
            "TPU_NAME": name,
            "TPU_ZONE": self.config.tpu.zone,
            "TPU_WORKER_COUNT": str(self.num_workers),
            "BUCKET_MOUNT": self.config.storage.mount,
            "JOBMAN_QUEUE_NAME": self.config.name,
        }
        exports = "\n".join(f"export {key}={shlex.quote(value)}" for key, value in runtime_env.items())
        args = " ".join(shlex.quote(str(value)) for value in task["run"].get("args", []))
        remote_root = f"/home/{self.config.remote.user}/.local/state/jobman/jobs/{job_id}/attempt-{attempt}"
        remote_script = f"{remote_root}/run.sh"
        workspace = f"{remote_root}/source"
        source = task["source"]
        if source.get("mode") == "preinstalled":
            # The snapshotted workload script validates its region-local
            # runtime. Do not clone a placeholder repository or delete files
            # belonging to that preinstalled runtime.
            prepare_source = f"mkdir -p {shlex.quote(workspace)}"
        else:
            prepare_source = f"""rm -rf {shlex.quote(workspace)}
git clone --no-checkout -- {shlex.quote(source['repo'])} {shlex.quote(workspace)}
git -C {shlex.quote(workspace)} fetch --depth=1 origin -- {shlex.quote(source['ref'])}
git -C {shlex.quote(workspace)} checkout --detach FETCH_HEAD"""
        checkpoint_setup = ""
        if task.get("hf_checkpoint"):
            cache = f"/home/{self.config.remote.user}/.cache/jobman/checkpoints"
            checkpoint_setup = (
                f"JOBMAN_CHECKPOINT_DIR=$(python3 {shlex.quote(remote_root + '/hf_transfer.py')} "
                f"{shlex.quote(remote_root + '/hf_checkpoint.json')} {shlex.quote(cache)})\n"
                "export JOBMAN_CHECKPOINT_DIR"
            )
        command_script = f"""
set -euo pipefail
mkdir -p {shlex.quote(remote_root)}
{prepare_source}
cd {shlex.quote(workspace)}
{exports}
{checkpoint_setup}
bash {shlex.quote(remote_script)} {args}
"""
        local_script = snapshot_dir / "run.sh"

        def run_worker(worker: int) -> WorkerResult:
            log = log_dir / f"worker-{worker}.log"
            mkdir_rc = self._run_ssh(name, worker, f"mkdir -p {shlex.quote(remote_root)}", log)
            if mkdir_rc:
                return WorkerResult(worker, mkdir_rc, "TRANSPORT_OR_SETUP", str(log))
            scp = self._run(self._scp_command(name, worker, local_script, remote_script))
            if scp.returncode:
                with log.open("a") as handle:
                    handle.write((scp.stderr or "") + "\n")
                return WorkerResult(worker, scp.returncode, "TRANSPORT_OR_SETUP", str(log))
            if task.get("hf_checkpoint"):
                for filename in ("hf_transfer.py", "hf_checkpoint.json"):
                    source_file = checkpoint_source if filename == "hf_checkpoint.json" else snapshot_dir / filename
                    copied = self._run(self._scp_command(name, worker, source_file, remote_root + "/" + filename))
                    if copied.returncode:
                        with log.open("a") as handle:
                            handle.write((copied.stderr or "") + "\n")
                        return WorkerResult(worker, copied.returncode, "TRANSPORT_OR_SETUP", str(log))
            rc = self._run_ssh(name, worker, self._output_on_tpu(command_script, f"{remote_root}/worker-{worker}.log"), log)
            return WorkerResult(worker, rc, "OK" if rc == 0 else "NONZERO", str(log))

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected)) as executor:
            results = list(executor.map(run_worker, selected))
        serialized = {result.worker: asdict(result) for result in results}
        if all(result.returncode == 0 for result in results):
            return TaskResult("SUCCEEDED", "all workers exited successfully", serialized)
        if self.node_is_gone(name):
            return TaskResult("PREEMPTED", "TPU was preempted or removed during execution", serialized)
        if any(result.kind == "TRANSPORT_OR_SETUP" or result.returncode == 255 for result in results):
            return TaskResult("INFRA_ERROR", "worker transport failed while TPU remained allocated", serialized)
        failed = [result.worker for result in results if result.returncode]
        return TaskResult("TASK_FAILED", f"task exited nonzero on workers {failed}", serialized)
