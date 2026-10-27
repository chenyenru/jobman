from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Callable, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from jobman.database import Database
from jobman.config import HFCheckpoint, HFLatestCheckpoint


FRESH_AFTER_SECONDS = 120
STALE_AFTER_SECONDS = 600
CLOUD_COMMAND_TIMEOUT_SECONDS = 30
DISPATCHER_TTL_SECONDS = 300
PROGRESS_WINDOW_SECONDS = 300
_READY_VM_STATES = {"ACTIVE", "READY"}
_ACTIVE_QR_STATES = {"ACTIVE"}
_PROVISIONING_QR_STATES = {"ACCEPTED", "CREATING", "PROVISIONING", "WAITING_FOR_RESOURCES"}
_GONE_VM_STATES = {"NOT_FOUND", "PREEMPTED", "STOPPED", "SUSPENDED", "TERMINATED"}
_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
_BOARD_JOB_STATES = {
    "WAITING", "QUEUED", "PROVISIONING", "PREPARING", "RUNNING", "RETRY_WAIT"
}
EXPERIMENT_LIFECYCLES = {"ACTIVE", "PAUSED", "COMPLETED", "ABANDONED"}
EXPERIMENT_JOB_ROLES = {"WORKLOAD", "CAPACITY_REQUEST", "FINALIZER"}
_ALLOWED_BOARD_COMMAND_PREFIXES = (
    ("gcloud", "compute", "tpus", "tpu-vm", "describe"),
    ("gcloud", "compute", "tpus", "queued-resources", "describe"),
    # Zone-wide Cloud TPU API listings (not Cloud Storage): one call per zone
    # replaces a describe pair per registered resource during reconcile.
    ("gcloud", "compute", "tpus", "tpu-vm", "list"),
    ("gcloud", "compute", "tpus", "queued-resources", "list"),
    # Cloud Storage Buckets.get is a Class B metadata read. Keep this exact:
    # no bucket/object listing, copying, rewriting, composing, or writing.
    ("gcloud", "storage", "buckets", "describe"),
)


class BoardError(ValueError):
    """Raised when control-board configuration or state is invalid."""


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=_NAME_PATTERN)
    title: str = Field(min_length=1)
    task_kind: Literal['inference', 'training'] | None = None
    portable_task: str | None = None
    compatible_accelerators: list[str] = Field(min_length=1)
    allowed_regions: list[str] = Field(min_length=1)
    artifact_buckets: dict[str, list[str]] = Field(default_factory=dict)
    current_job_id: str | None = None
    owner_task_id: str | None = None
    checkpoint_id: str | None = None
    hf_checkpoint: HFCheckpoint | HFLatestCheckpoint | None = None
    assigned_resource_ids: list[str] = Field(default_factory=list)
    priority: Literal["low", "normal", "high", "urgent"] = "normal"

    @field_validator("assigned_resource_ids", mode="before")
    @classmethod
    def normalize_empty_assignments(cls, value):
        # A YAML key with no children decodes as null. It has the same intent
        # as an omitted assignment list, not a reason to disable the board.
        return [] if value is None else value

    @model_validator(mode="after")
    def validate_regions(self) -> "ExperimentConfig":
        if len(self.assigned_resource_ids) != len(set(self.assigned_resource_ids)):
            raise ValueError("assigned_resource_ids must not contain duplicates")
        if len(self.compatible_accelerators) != len(set(self.compatible_accelerators)):
            raise ValueError("compatible_accelerators must not contain duplicates")
        if len(self.allowed_regions) != len(set(self.allowed_regions)):
            raise ValueError("allowed_regions must not contain duplicates")
        unknown = sorted(set(self.artifact_buckets) - set(self.allowed_regions))
        if unknown:
            raise ValueError(f"artifact_buckets contains disallowed regions: {unknown}")
        for region, buckets in self.artifact_buckets.items():
            if not buckets:
                raise ValueError(f"artifact_buckets[{region!r}] must not be empty")
            if len(buckets) != len(set(buckets)):
                raise ValueError(f"artifact_buckets[{region!r}] contains duplicates")
        return self


_UTC_TIME_PATTERN = r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$"


class UTCWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: str = Field(pattern=_UTC_TIME_PATTERN)
    end: str = Field(pattern=_UTC_TIME_PATTERN)

    @model_validator(mode="after")
    def validate_nonempty(self) -> "UTCWindow":
        if self.start == self.end:
            raise ValueError("UTC window start and end must differ; use mode=anytime")
        return self


class AvailabilityProfile(BaseModel):
    """Historical placement guidance applied to matching Jobman queues."""

    model_config = ConfigDict(extra="forbid")

    zone: str = Field(min_length=3)
    accelerator_family: str = Field(pattern=r"^v[0-9]+[a-z]*$")
    mode: Literal["windowed", "anytime", "avoid"] = "windowed"
    recommended_utc_windows: list[UTCWindow] = Field(default_factory=list)
    avoid_utc_windows: list[UTCWindow] = Field(default_factory=list)
    historical_probe_success_percent: float | None = Field(default=None, ge=0, le=100)
    history_start: str | None = None
    history_end: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def validate_mode(self) -> "AvailabilityProfile":
        if self.mode == "windowed" and not self.recommended_utc_windows:
            raise ValueError("windowed availability profile requires a recommended UTC window")
        return self


class BoardRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    ignored_queues: list[str] = Field(default_factory=list)
    availability_profiles: list[AvailabilityProfile] = Field(default_factory=list)
    experiments: list[ExperimentConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "BoardRegistry":
        if len(self.ignored_queues) != len(set(self.ignored_queues)):
            raise ValueError("ignored_queues must not contain duplicates")
        ids = [experiment.id for experiment in self.experiments]
        duplicates = sorted({value for value in ids if ids.count(value) > 1})
        if duplicates:
            raise ValueError(f"duplicate experiment ids: {duplicates}")
        assigned = [resource_id for experiment in self.experiments
                    for resource_id in experiment.assigned_resource_ids]
        if len(assigned) != len(set(assigned)):
            raise ValueError("a resource may be assigned to only one experiment")
        profile_keys = [
            (profile.zone, profile.accelerator_family)
            for profile in self.availability_profiles
        ]
        duplicate_profiles = sorted({key for key in profile_keys if profile_keys.count(key) > 1})
        if duplicate_profiles:
            raise ValueError(f"duplicate availability profiles: {duplicate_profiles}")
        return self

    def experiment(self, experiment_id: str) -> ExperimentConfig:
        for experiment in self.experiments:
            if experiment.id == experiment_id:
                return experiment
        raise BoardError(f"experiment not found in registry: {experiment_id}")


@dataclass(frozen=True)
class CloudObservation:
    vm_state: str
    queued_resource_state: str
    observed_at: float
    error: str | None = None


@dataclass(frozen=True)
class BucketObservation:
    bucket: str
    location_type: str
    location: str
    observed_at: float
    error: str | None = None


def default_registry_path(database: Database) -> Path:
    override = os.environ.get("JOBMAN_BOARD_REGISTRY")
    return Path(override).expanduser().resolve() if override else database.root / "control-board.yaml"


def load_registry(path: Path) -> BoardRegistry:
    if not path.exists():
        return BoardRegistry()
    try:
        payload = yaml.safe_load(path.read_text()) or {}
        return BoardRegistry.model_validate(payload)
    except Exception as exc:
        raise BoardError(f"invalid control-board registry {path}: {exc}") from exc


def tpu_region(zone: str) -> str:
    parts = zone.rsplit("-", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise BoardError(f"cannot derive TPU region from zone: {zone!r}")
    return parts[0].lower()


def _project_args(project: str | None) -> list[str]:
    return ["--project", project] if project else []


def _command_error(result: subprocess.CompletedProcess) -> str:
    return ((result.stderr or "") + "\n" + (result.stdout or "")).strip()


def _is_not_found(text: str) -> bool:
    lowered = text.lower()
    return "not_found" in lowered or "was not found" in lowered or "could not fetch resource" in lowered


def _assert_board_command_is_class_a_free(command: list[str]) -> None:
    """Fail closed if a control-board subprocess is not explicitly approved."""
    command_tuple = tuple(command)
    if not any(
        command_tuple[:len(prefix)] == prefix
        for prefix in _ALLOWED_BOARD_COMMAND_PREFIXES
    ):
        raise BoardError(
            "control-board command rejected by zero-Class-A policy: "
            + " ".join(command)
        )


def _run_board_command(
    runner: Callable[..., subprocess.CompletedProcess],
    command: list[str],
) -> subprocess.CompletedProcess:
    _assert_board_command_is_class_a_free(command)
    return runner(
        command,
        text=True,
        capture_output=True,
        check=False,
        timeout=CLOUD_COMMAND_TIMEOUT_SECONDS,
    )


class CloudProbe:
    """Read exact TPU VM and queued-resource state without using Cloud Storage."""

    def __init__(self, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run):
        self.runner = runner

    def _state(self, command: list[str]) -> tuple[str, str | None]:
        try:
            result = _run_board_command(self.runner, command)
        except subprocess.TimeoutExpired:
            return "UNKNOWN", f"cloud describe timed out after {CLOUD_COMMAND_TIMEOUT_SECONDS}s"
        if result.returncode:
            detail = _command_error(result)
            if _is_not_found(detail):
                return "NOT_FOUND", None
            return "UNKNOWN", detail or "cloud describe failed"
        return (result.stdout or "").strip().upper() or "UNKNOWN", None

    def observe(
        self,
        *,
        name: str,
        zone: str,
        project: str | None,
        observed_at: float | None = None,
    ) -> CloudObservation:
        vm_command = [
            "gcloud", "compute", "tpus", "tpu-vm", "describe", name,
            "--zone", zone, "--format=value(state)", *_project_args(project),
        ]
        qr_command = [
            "gcloud", "compute", "tpus", "queued-resources", "describe", name,
            "--zone", zone, "--format=value(state.state)", *_project_args(project),
        ]
        with ThreadPoolExecutor(max_workers=2) as executor:
            vm_future = executor.submit(self._state, vm_command)
            qr_future = executor.submit(self._state, qr_command)
            vm_state, vm_error = vm_future.result()
            qr_state, qr_error = qr_future.result()
        errors = [error for error in (vm_error, qr_error) if error]
        return CloudObservation(
            vm_state=vm_state,
            queued_resource_state=qr_state,
            observed_at=observed_at or time.time(),
            error="; ".join(errors) if errors else None,
        )

    def _list_states(self, command: list[str], state_key: tuple[str, ...]) -> tuple[dict[str, str] | None, str | None]:
        try:
            result = _run_board_command(self.runner, command)
        except subprocess.TimeoutExpired:
            return None, f"cloud list timed out after {CLOUD_COMMAND_TIMEOUT_SECONDS}s"
        if result.returncode:
            return None, _command_error(result) or "cloud list failed"
        try:
            items = json.loads(result.stdout or "[]")
            states = {}
            for item in items:
                value = item
                for key in state_key:
                    value = (value or {}).get(key)
                states[str(item["name"]).rsplit("/", 1)[-1]] = (str(value or "").strip().upper() or "UNKNOWN")
            return states, None
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            return None, f"cloud list returned unparseable output: {exc}"

    def observe_zone(
        self,
        *,
        names: list[str],
        zone: str,
        project: str | None,
        observed_at: float | None = None,
    ) -> dict[str, CloudObservation]:
        """Observe many resources with one VM list and one queued-resource list.

        A name absent from a successful listing is NOT_FOUND, exactly as a
        describe would report it; a failed listing is UNKNOWN with the error.
        """
        vm_command = [
            "gcloud", "compute", "tpus", "tpu-vm", "list",
            "--zone", zone, "--format=json(name,state)", *_project_args(project),
        ]
        qr_command = [
            "gcloud", "compute", "tpus", "queued-resources", "list",
            "--zone", zone, "--format=json(name,state.state)", *_project_args(project),
        ]
        with ThreadPoolExecutor(max_workers=2) as executor:
            vm_future = executor.submit(self._list_states, vm_command, ("state",))
            qr_future = executor.submit(self._list_states, qr_command, ("state", "state"))
            vm_states, vm_error = vm_future.result()
            qr_states, qr_error = qr_future.result()
        errors = [error for error in (vm_error, qr_error) if error]
        at = observed_at or time.time()
        return {
            name: CloudObservation(
                vm_state="UNKNOWN" if vm_states is None else vm_states.get(name, "NOT_FOUND"),
                queued_resource_state="UNKNOWN" if qr_states is None else qr_states.get(name, "NOT_FOUND"),
                observed_at=at,
                error="; ".join(errors) if errors else None,
            )
            for name in names
        }


class BucketProbe:
    """Read exact bucket metadata. This is Class B and never lists objects."""

    def __init__(self, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run):
        self.runner = runner

    def observe(
        self,
        *,
        bucket: str,
        project: str | None,
        observed_at: float | None = None,
    ) -> BucketObservation:
        result = _run_board_command(
            self.runner,
            [
                "gcloud", "storage", "buckets", "describe", f"gs://{bucket}",
                "--format=json", *_project_args(project),
            ],
        )
        now = observed_at or time.time()
        if result.returncode:
            return BucketObservation(
                bucket=bucket,
                location_type="UNKNOWN",
                location="UNKNOWN",
                observed_at=now,
                error=_command_error(result) or "bucket metadata read failed",
            )
        try:
            payload = json.loads(result.stdout or "{}")
        except json.JSONDecodeError as exc:
            return BucketObservation(
                bucket=bucket,
                location_type="UNKNOWN",
                location="UNKNOWN",
                observed_at=now,
                error=f"invalid bucket metadata JSON: {exc}",
            )
        return BucketObservation(
            bucket=bucket,
            location_type=str(
                payload.get("location_type", payload.get("locationType", "UNKNOWN"))
            ).upper(),
            location=str(payload.get("location", "UNKNOWN")).lower(),
            observed_at=now,
        )


def _queue_config(row) -> dict:
    try:
        payload = json.loads(row["config_json"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise BoardError(f"queue {row['name']} has invalid stored configuration: {exc}") from exc
    tpu = payload.get("tpu") or {}
    storage = payload.get("storage") or {}
    zone = str(tpu.get("zone") or "")
    if not zone:
        raise BoardError(f"queue {row['name']} has no TPU zone")
    return {
        "name": row["name"],
        "status": row["status"],
        "updated_at": row["updated_at"],
        "project": tpu.get("project"),
        "zone": zone,
        "region": tpu_region(zone),
        "accelerator": str(tpu.get("accelerator") or ""),
        "spot": bool(tpu.get("spot", True)),
        "bucket": str(storage.get("bucket") or ""),
    }


def freshness(observed_at: float | None, *, now: float) -> str:
    if (type(observed_at) not in (int, float) or not math.isfinite(observed_at)
            or observed_at <= 0 or observed_at > now):
        return "unknown"
    age = now - observed_at
    if age < FRESH_AFTER_SECONDS:
        return "fresh"
    if age <= STALE_AFTER_SECONDS:
        return "aging"
    return "stale"


def _workload_seen_at(database: Database, job_id: str) -> float | None:
    attempts = database.attempts(job_id)
    if not attempts:
        return None
    latest = attempts[-1]
    candidates = [
        latest["controller_updated_at"],
        latest["ended_at"],
        latest["started_at"],
    ]
    return max((float(value) for value in candidates if value is not None), default=None)


def _looks_like_capacity_request(task_name: str) -> bool:
    lowered = task_name.lower()
    return "hold" in lowered or "capacity" in lowered


def _effective_cloud_state(vm_state: str, queued_resource_state: str) -> str:
    """Prefer an active queued-resource state while its TPU VM does not exist yet."""
    if vm_state in _GONE_VM_STATES and queued_resource_state in _PROVISIONING_QR_STATES:
        return queued_resource_state
    return vm_state


def _mismatch(resource: dict) -> str | None:
    if resource["cloud_freshness"] != "fresh" or resource["cloud_error"]:
        return None
    recorded = resource["jobman_state"]
    vm = resource["vm_state"]
    qr = resource["queued_resource_state"]
    if recorded == "ABSENT" and (
        vm not in _GONE_VM_STATES or qr not in {"NOT_FOUND", "FAILED", "SUSPENDED"}
    ):
        return f"JOBMAN_ABSENT_CLOUD_{vm}_{qr}"
    if (
        recorded == "PROVISIONING"
        and vm in _GONE_VM_STATES
        and qr in _PROVISIONING_QR_STATES
    ):
        return None
    if recorded in {"PROVISIONING", "PREPARING", "READY", "BUSY"} and vm in _GONE_VM_STATES:
        return f"JOBMAN_{recorded}_CLOUD_{vm}"
    if recorded == "PROVISIONING" and vm in _READY_VM_STATES and qr in _ACTIVE_QR_STATES:
        return "JOBMAN_PROVISIONING_CLOUD_READY"
    if recorded == "READY" and vm not in _READY_VM_STATES:
        return f"JOBMAN_READY_CLOUD_{vm}"
    if recorded == "BUSY" and not resource["job_id"]:
        return "JOBMAN_BUSY_WITHOUT_ACTIVE_JOB"
    return None


def _verified_idle(resource: dict) -> bool:
    """An empty scheduler slot is not proof of idle TPU workers."""
    return bool(
        resource.get("worker_observation", {}).get("state") == "IDLE"
        and resource.get("worker_observation", {}).get("freshness") == "fresh"
        and not resource.get("external_run_id")
        and (not resource["job_id"] or (resource.get("reservation", {}).get("kind") == "CAPACITY_HOLD"
                                         and resource["reservation"].get("confirmed") is True))
        and resource["cloud_freshness"] == "fresh"
        and not resource["cloud_error"]
        and resource["vm_state"] in _READY_VM_STATES
        and resource["queued_resource_state"] in _ACTIVE_QR_STATES | {"UNKNOWN"}
    )


def _accelerator_family(accelerator: str) -> str:
    return accelerator.lower().split("-", 1)[0]


def _utc_minutes(value: str) -> int:
    hour, minute = value.split(":", 1)
    return int(hour) * 60 + int(minute)


def _window_contains(window: UTCWindow, minute: int) -> bool:
    start = _utc_minutes(window.start)
    end = _utc_minutes(window.end)
    if start < end:
        return start <= minute < end
    return minute >= start or minute < end


def _window_label(windows: list[UTCWindow], *, mode: str) -> str:
    if mode == "anytime":
        return "ANYTIME"
    if mode == "avoid":
        return "AVOID"
    return ", ".join(f"{window.start}-{window.end}" for window in windows)


def _next_window_start(windows: list[UTCWindow], now: datetime) -> datetime | None:
    candidates = []
    for window in windows:
        hour, minute = (int(value) for value in window.start.split(":"))
        candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= now:
            candidate += timedelta(days=1)
        candidates.append(candidate)
    return min(candidates, default=None)


def _counts(values) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if value is None:
            continue
        counts[value] = counts.get(value, 0) + 1
    return counts


def build_availability_tracker(
    registry: BoardRegistry,
    *,
    queues: list[dict],
    resources: list[dict],
    capacity_requests: list[dict],
    now: float,
) -> list[dict]:
    """Combine static UTC guidance with the current cached Jobman/cloud state."""
    current = datetime.fromtimestamp(now, timezone.utc)
    minute = current.hour * 60 + current.minute
    tracked: list[dict] = []
    for profile in registry.availability_profiles:
        matching_queues = [
            queue for queue in queues
            if queue["zone"] == profile.zone
            and _accelerator_family(queue["accelerator"]) == profile.accelerator_family
        ]
        queue_names = {queue["name"] for queue in matching_queues}
        matching_resources = [
            resource for resource in resources if resource["queue"] in queue_names
        ]
        matching_requests = [
            request for request in capacity_requests if request["queue"] in queue_names
        ]
        window_open = profile.mode == "anytime" or (
            profile.mode == "windowed"
            and any(
                _window_contains(window, minute)
                for window in profile.recommended_utc_windows
            )
        )
        avoid_open = any(
            _window_contains(window, minute)
            for window in profile.avoid_utc_windows
        )
        next_start = (
            _next_window_start(profile.recommended_utc_windows, current)
            if profile.mode == "windowed" and not window_open
            else None
        )
        verified_idle = sum(resource["verified_idle"] for resource in matching_resources)
        running_queues = sum(queue["status"] == "RUNNING" for queue in matching_queues)
        if not matching_queues:
            action = "UNTRACKED"
        elif verified_idle:
            action = "USE_READY_CAPACITY"
        elif not running_queues:
            action = "QUEUE_ATTENTION"
        elif profile.mode == "avoid" or avoid_open:
            action = "AVOID"
        elif profile.mode == "anytime":
            action = "ANYTIME_IF_QUOTA"
        elif window_open:
            action = "PREFERRED_WINDOW"
        else:
            action = "WAIT_FOR_WINDOW"
        tracked.append(
            {
                "zone": profile.zone,
                "accelerator_family": profile.accelerator_family,
                "mode": profile.mode,
                "recommended_utc_window": _window_label(
                    profile.recommended_utc_windows, mode=profile.mode
                ),
                "avoid_utc_window": _window_label(
                    profile.avoid_utc_windows, mode="windowed"
                ) if profile.avoid_utc_windows else None,
                "window_state": (
                    "AVOID" if profile.mode == "avoid" or avoid_open
                    else "OPEN" if window_open else "CLOSED"
                ),
                "next_window_start": next_start.isoformat().replace("+00:00", "Z") if next_start else None,
                "historical_probe_success_percent": profile.historical_probe_success_percent,
                "history_start": profile.history_start,
                "history_end": profile.history_end,
                "note": profile.note,
                "queues": sorted(queue_names),
                "queue_states": _counts(queue["status"] for queue in matching_queues),
                "jobman_resource_states": _counts(
                    resource["jobman_state"] for resource in matching_resources
                ),
                "cloud_states": _counts(
                    resource["cloud_state"] for resource in matching_resources
                ),
                "cloud_freshness": _counts(
                    resource["cloud_freshness"] for resource in matching_resources
                ),
                "capacity_request_states": _counts(
                    request["status"] for request in matching_requests
                ),
                "verified_idle": verified_idle,
                "action": action,
            }
        )
    return tracked


def _dispatcher_freshness(observed_at, *, now: float) -> str:
    if (isinstance(observed_at, bool) or not isinstance(observed_at, (int, float))
            or not math.isfinite(observed_at) or observed_at <= 0 or observed_at > now):
        return 'unknown'
    return 'fresh' if now - observed_at <= DISPATCHER_TTL_SECONDS else 'stale'


def _dispatcher_status(database: Database, *, now: float) -> tuple[dict, dict]:
    """Read one controller-local receipt; never refresh cloud or workload state."""
    status = {'mode': 'unknown', 'freshness': 'unknown', 'observed_at': None,
              'adapters': [], 'errors': [], 'ttl_seconds': DISPATCHER_TTL_SECONDS}
    try:
        with (database.root / 'fleet-dispatch.json').open() as receipt:
            data = receipt.read(2_000_001)
        if len(data) > 2_000_000:
            raise ValueError('receipt exceeds 2 MB')
        payload = json.loads(data)
        if (not isinstance(payload, dict) or type(payload.get('schema_version')) is not int
                or payload['schema_version'] != 1
                or payload.get('mode') not in {'enabled', 'dry-run', 'observe-only'}
                or not isinstance(payload.get('resources'), list)
                or not isinstance(payload.get('adapters'), list)
                or not isinstance(payload.get('errors'), list)):
            raise ValueError('invalid schema')
        age = _dispatcher_freshness(payload.get('observed_at'), now=now)
        if age == 'unknown':
            raise ValueError('invalid observation time')
        indexed = {}
        for row in payload['resources']:
            if not isinstance(row, dict):
                raise ValueError('invalid resource row')
            required = ('resource_id', 'tpu_name', 'autostart_state', 'reason')
            if any(not isinstance(row.get(key), str) for key in required):
                raise ValueError('invalid resource fields')
            if not row['resource_id'] or not row['tpu_name'] or not row['autostart_state']:
                raise ValueError('missing resource identity or state')
            if row['resource_id'] in indexed:
                raise ValueError('duplicate resource identity')
            indexed[row['resource_id']] = row
        status.update(mode=payload['mode'] if age == 'fresh' else 'unknown',
                      freshness=age, observed_at=payload['observed_at'],
                      adapters=payload['adapters'] if age == 'fresh' else [],
                      errors=payload['errors'])
        return status, indexed
    except FileNotFoundError:
        status['errors'] = ['No fleet dispatcher observation recorded']
    except (OSError, ValueError, TypeError) as exc:
        status['errors'] = [f'Cannot read fleet dispatcher observation: {exc}']
    return status, {}


def _resource_autostart(resource: dict, dispatcher: dict, rows: dict, *, now: float) -> dict:
    result = {'autostart_state': 'UNKNOWN', 'autostart_reason': 'No matching dispatcher observation',
              'autostart_freshness': 'unknown', 'autostart_observed_at': None,
              'autostart_adapter': None}
    row = rows.get(resource['resource_id'])
    if row is None or row['tpu_name'] != resource['tpu_name']:
        return result
    age = _dispatcher_freshness(row.get('observed_at'), now=now)
    if dispatcher['freshness'] != 'fresh':
        age = dispatcher['freshness']
    result.update(autostart_freshness=age,
                  autostart_observed_at=row.get('observed_at') if age != 'unknown' else None)
    if age == 'fresh':
        result.update(autostart_state=row['autostart_state'], autostart_reason=row['reason'],
                      autostart_adapter=row.get('adapter'))
    else:
        result['autostart_reason'] = 'Dispatcher observation is stale or invalid; eligibility is unknown'
    return result


def _worker_observation_rows(database: Database, *, now: float) -> tuple[dict, str | None]:
    """Read one bounded local receipt; rendering never polls worker devices."""
    try:
        with (database.root / 'board-worker-observations.json').open() as handle:
            encoded = handle.read(2_000_001)
        if len(encoded) > 2_000_000:
            raise ValueError('receipt exceeds 2 MB')
        payload = json.loads(encoded)
        if (not isinstance(payload, dict) or type(payload.get('schema_version')) is not int
                or payload['schema_version'] != 1 or not isinstance(payload.get('resources'), list)
                or freshness(payload.get('observed_at'), now=now) == 'unknown'):
            raise ValueError('invalid schema or receipt timestamp')
        result = {}
        for row in payload['resources']:
            if (not isinstance(row, dict) or not isinstance(row.get('resource_id'), str)
                    or not row['resource_id'] or row['resource_id'] in result):
                raise ValueError('invalid or duplicate resource identity')
            result[row['resource_id']] = {**row, '_receipt_observed_at': payload['observed_at']}
        return result, None
    except FileNotFoundError:
        return {}, 'No worker/device observation recorded; waiting for the workload observer.'
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        return {}, f'Worker observation receipt could not be read: {exc}'


def _resource_worker_observation(resource: dict, rows: dict, error: str | None, *, now: float) -> dict:
    result = {'state': 'UNKNOWN', 'reason': error or 'No matching worker/device observation recorded.',
              'observed_at': None, 'freshness': 'unknown', 'workers_expected': None,
              'workers_observed': 0, 'source': 'worker-observer'}
    row = rows.get(resource['resource_id'])
    if row is None:
        return result
    if row.get('resource_identity') != resource['assignment_identity']:
        result['reason'] = 'Worker observation belongs to a different TPU generation or configuration.'
        return result
    seen_at = row.get('observed_at')
    if (freshness(seen_at, now=now) == 'unknown'
            or seen_at > row['_receipt_observed_at']):
        result['reason'] = 'Worker observation timestamp is invalid or later than its receipt.'
        return result
    result.update(observed_at=seen_at, freshness=freshness(seen_at, now=now))
    if row.get('error'):
        result['reason'] = 'Worker probe failed: ' + str(row['error'])[:1000]
        return result
    expected, workers = row.get('workers_expected'), row.get('workers')
    result['workers_expected'] = expected if type(expected) is int and 0 < expected <= 4096 else None
    if not isinstance(workers, list) or result['workers_expected'] is None:
        result['reason'] = 'Worker observation lacks an exact expected worker count and complete worker list.'
        return result
    result['workers_observed'] = len(workers)
    if (len(workers) != expected or any(not isinstance(worker, dict) for worker in workers)
            or any(type(worker.get('index')) is not int for worker in workers)
            or sorted(worker['index'] for worker in workers) != list(range(expected))):
        result['reason'] = 'Worker observation is incomplete or has duplicate worker indexes.'
        return result
    if any(freshness(worker.get('observed_at'), now=now) == 'unknown'
           or worker['observed_at'] > row['_receipt_observed_at'] for worker in workers):
        result.update(freshness='unknown', observed_at=None,
                      reason='At least one worker timestamp is invalid or later than its receipt.')
        return result
    seen_at = min(seen_at, *(worker['observed_at'] for worker in workers))
    result.update(observed_at=seen_at, freshness=freshness(seen_at, now=now))
    if result['freshness'] != 'fresh':
        result['reason'] = 'Worker/device evidence is aging or stale; refresh all workers before assigning.'
        return result
    if any(worker.get('error') or not isinstance(worker.get('boot_id'), str)
           or not worker['boot_id'] or not isinstance(worker.get('processes'), list)
           or not isinstance(worker.get('device_pids'), list) for worker in workers):
        result['reason'] = 'At least one worker lacks a successful process, boot, or device observation.'
        return result
    if any(worker['processes'] or worker['device_pids'] for worker in workers):
        result.update(state='ACTIVE', reason='Fresh worker processes or TPU device holders were observed.')
    elif all(worker.get('device_idle') is True for worker in workers):
        result.update(state='IDLE', reason=f'All {expected} workers positively report no workload processes or TPU device holders.')
    else:
        result['reason'] = 'Empty process lists do not establish positive all-worker device idleness.'
    return result


def _resource_availability(resource: dict, *, now: float) -> dict:
    worker = resource['worker_observation']
    activity = resource['workload_activity']
    active_work = (activity['state'] in {'PROGRESSING', 'ACTIVE_PROCESS'}
                   and _recent_evidence(activity.get('observed_at'), now=now))
    result = {'state': 'UNKNOWN', 'label': 'Needs verification', 'reason': worker['reason'],
              'observed_at': worker['observed_at'], 'freshness': worker['freshness'],
              'can_assign': False, 'evidence_source': worker['source']}
    if worker['state'] == 'ACTIVE' or active_work:
        result.update(state='ACTIVE', label='Workload observed',
                      reason=worker['reason'] if worker['state'] == 'ACTIVE' else activity['reason'])
        if active_work:
            result.update(observed_at=activity['observed_at'], freshness='fresh', evidence_source='workload-observer')
        return result
    if resource.get('external_run_id'):
        result['reason'] = 'An external workload claim still owns this TPU; missing or stale activity does not release it.'
        return result
    if resource['cloud_error'] or resource['cloud_freshness'] != 'fresh':
        result['reason'] = ('Cloud verification failed: ' + resource['cloud_error'] if resource['cloud_error'] else
                            'Cloud observation is missing, aging, or stale; refresh exact TPU state.')
        return result
    if (resource['queued_resource_state'] in _PROVISIONING_QR_STATES
            or resource['cloud_state'] in _PROVISIONING_QR_STATES):
        result.update(state='PROVISIONING', label='Awaiting capacity',
                      reason='Cloud TPU capacity is still provisioning.',
                      observed_at=resource['cloud_observed_at'], freshness='fresh', evidence_source='cloud-tpu')
        return result
    if resource['vm_state'] in _GONE_VM_STATES:
        result.update(state='UNAVAILABLE', label='No ready TPU',
                      reason='The latest exact cloud observation reports ' + resource['vm_state'] + '.',
                      observed_at=resource['cloud_observed_at'], freshness='fresh', evidence_source='cloud-tpu')
        return result
    if worker['state'] == 'IDLE' and resource['vm_state'] in _READY_VM_STATES:
        result.update(state='IDLE', label='Idle · reserved' if resource['reservation']['kind'] != 'NONE' else 'Idle · available',
                      can_assign=resource['verified_idle'])
        if not resource['verified_idle']:
            result['reason'] += ' Existing workload or unverified job ownership must be resolved before reassignment.'
    return result


def _task_kind(experiment: ExperimentConfig) -> str:
    if experiment.task_kind:
        return experiment.task_kind
    return 'training' if re.search(r'\b(grpo|training)\b', experiment.id + ' ' + experiment.title, re.I) else 'inference'


def _activity(state: str, reason: str, observed_at=None, *, last_change_at=None, progress_delta=None) -> dict:
    labels = {'PROGRESSING': 'Progress observed',
              'ACTIVE_PROCESS': 'Process present · no new progress observed',
              'UNVERIFIED': 'Work activity unverified', 'WAITING': 'Waiting for work',
              'COMPLETED': 'Completed'}
    return {'state': state, 'label': labels[state], 'reason': reason, 'observed_at': observed_at,
            'last_change_at': last_change_at, 'progress_delta': progress_delta,
            'window_seconds': PROGRESS_WINDOW_SECONDS}


def _recent_evidence(observed_at, *, now: float, window: int = FRESH_AFTER_SECONDS) -> bool:
    return (type(observed_at) in (int, float) and math.isfinite(observed_at)
            and 0 <= now - observed_at < window)


def _progress(completed, total, unit: str) -> dict:
    completed = completed if type(completed) is int and completed >= 0 else None
    total = total if type(total) is int and total >= 0 else None
    if completed is not None and total is not None and completed > total:
        completed = None
    return {'completed': completed, 'total': total, 'unit': unit}


def _detail_json(value) -> dict:
    if not isinstance(value, str) or len(value) > 131072:
        return {}
    try:
        result = json.loads(value)
    except (ValueError, TypeError, RecursionError):
        return {}
    return result if isinstance(result, dict) else {}


def _heartbeat_history(database: Database, experiment_id: str) -> list[dict]:
    # Bounded controller-local SQL, never worker or object-store discovery.
    with database.connect() as connection:
        return [dict(row) for row in connection.execute(
            'SELECT * FROM workload_heartbeats WHERE experiment_id=? ORDER BY id DESC LIMIT 32',
            (experiment_id,))]


def _heartbeat_belongs_to_run(heartbeat, run: dict) -> bool:
    if heartbeat['observed_at'] < run['created_at']:
        return False
    detail = heartbeat['detail']
    structured = _detail_json(detail)
    token = structured.get('run_id')
    if token is None and isinstance(detail, str):
        match = re.search(r'External run ([0-9a-f]{32})(?:\b|;)', detail, re.I)
        token = match.group(1) if match else None
    # Older observers did not persist a token. Their counters are accepted
    # only within the current attempt's time boundary; explicit mismatches
    # never inherit ownership from a newer process observation.
    return token is None or token == run['run_id']


def _heartbeat_change(run: dict, heartbeat, history: list[dict], *, now: float) -> tuple[float | None, int | None]:
    if not heartbeat or not history or history[0]['id'] != heartbeat['id']:
        return None, None
    last_change = None
    current_delta = None
    for index, (new, old) in enumerate(zip(history, history[1:])):
        # Crossing a claim, phase, counter reset, or job boundary is not proof
        # of progress by this attempt. Replica counters never enter this path.
        if (new['job_id'] != heartbeat['job_id'] or old['job_id'] != heartbeat['job_id']
                or new['phase'] != heartbeat['phase'] or old['phase'] != heartbeat['phase']
                or not _recent_evidence(new['observed_at'], now=now, window=PROGRESS_WINDOW_SECONDS)
                or not _recent_evidence(old['observed_at'], now=now, window=PROGRESS_WINDOW_SECONDS)
                or not _heartbeat_belongs_to_run(new, run) or not _heartbeat_belongs_to_run(old, run)
                or not run['created_at'] <= old['observed_at'] < new['observed_at']):
            continue
        previous = _progress(old['completed_units'], old['total_units'], '')
        current = _progress(new['completed_units'], new['total_units'], '')
        if (previous['completed'] is None or current['completed'] is None
                or current['total'] is None or current['total'] != previous['total']):
            continue
        delta = current['completed'] - previous['completed']
        if delta > 0:
            if last_change is None:
                last_change = new['observed_at']
            if index == 0:
                current_delta = delta
    return last_change, current_delta


def _replica_change(run: dict, detail: dict, progress: dict, *, now: float) -> tuple[float | None, int | None]:
    previous = detail.get('previous_progress')
    changed_at = detail.get('last_progress_change_at')
    delta = detail.get('progress_delta')
    if (detail.get('run_id') != run['run_id'] or not isinstance(detail.get('boot_id'), str)
            or not detail['boot_id'] or not isinstance(previous, dict)
            or type(delta) is not int or delta <= 0
            or not _recent_evidence(changed_at, now=now, window=PROGRESS_WINDOW_SECONDS)
            or not _recent_evidence(previous.get('observed_at'), now=changed_at, window=PROGRESS_WINDOW_SECONDS)
            or not _recent_evidence(progress.get('observed_at'), now=now)
            or not run['created_at'] <= previous['observed_at'] < changed_at <= progress['observed_at']):
        return None, None
    baseline = _progress(previous.get('completed'), previous.get('total'), '')
    if (baseline['completed'] is None or progress['completed'] is None
            or baseline['total'] is None or baseline['total'] != progress['total']
            or progress['completed'] - baseline['completed'] != delta):
        return None, None
    return changed_at, delta


def _external_work_detail(run: dict, experiment: ExperimentConfig | None, resource: dict | None,
                          heartbeat, history: list[dict], *, now: float, assigned_resource_ids=None) -> dict:
    role = 'replica' if 'replica' in run['shard_id'] else 'canonical'
    kind = _task_kind(experiment) if experiment else 'inference'
    unit = 'optimizer_steps' if kind == 'training' else 'predictions'
    detail = _detail_json(run.get('detail'))
    detail_identity_matches = detail.get('run_id', run['run_id']) == run['run_id']
    if not detail_identity_matches:
        detail = {}
    if detail.get('run_kind') == 'shared-shard-worker':
        role = 'shared-worker'
    detail_progress = detail.get('progress')
    if not isinstance(detail_progress, dict):
        detail_progress = {}
    progress = _progress(detail_progress.get('completed'), detail_progress.get('total'), unit)
    canonical_heartbeat = (role == 'canonical' and (run['shard_id'] == 'seed-0' or kind == 'training')
                           and heartbeat is not None and heartbeat['job_id'] is None
                           and _heartbeat_belongs_to_run(heartbeat, run))
    structured_time = detail.get('progress_observed_at', detail.get('observation_time'))
    if structured_time is None:
        structured_time = detail.get('observation_time')
    structured_newer = (isinstance(detail.get('progress'), dict)
                        and _recent_evidence(structured_time, now=now, window=10**10)
                        and (not canonical_heartbeat or structured_time > heartbeat['observed_at']))
    use_heartbeat_progress = canonical_heartbeat and not structured_newer
    if use_heartbeat_progress:
        progress = _progress(heartbeat['completed_units'], heartbeat['total_units'], unit)
    historical_heartbeat = None
    if progress['completed'] is None and role == 'canonical' and (run['shard_id'] == 'seed-0' or kind == 'training'):
        for previous in history:
            if previous['job_id'] is not None or not _heartbeat_belongs_to_run(previous, run):
                continue
            work_phases = ({'production', 'training', 'train', 'optimizer'} if kind == 'training' else
                           {'evaluation-process-running', 'evaluation-running', 'inference', 'inference-running',
                            'generation', 'generating', 'retaining-final-artifacts'})
            if previous['phase'] not in work_phases:
                continue
            previous_progress = _progress(previous['completed_units'], previous['total_units'], unit)
            if (previous_progress['completed'] is not None
                    and (progress['total'] is None or previous_progress['total'] == progress['total'])):
                historical_heartbeat = previous
                progress = previous_progress
                break
    retained = _progress(detail.get('retained_count'), progress['total'], unit)
    retained = retained if retained['completed'] is not None else None
    if retained and progress['completed'] is not None and progress['completed'] < retained['completed']:
        # A bounded log tail may lose its last progress line and report zero;
        # this cannot erase already retained predictions or prove a reset.
        progress['completed'] = None
    progress_observed_at = heartbeat['observed_at'] if use_heartbeat_progress else detail.get('progress_observed_at', run.get('observed_at'))
    if historical_heartbeat:
        progress_observed_at = historical_heartbeat['observed_at']
    progress_known = progress['completed'] is not None
    progress_freshness = (freshness(progress_observed_at, now=now)
                          if progress_known and _recent_evidence(progress_observed_at, now=now, window=10**10) else 'unknown')
    if historical_heartbeat and progress_known:
        progress_freshness = 'stale'
    progress.update(observed_at=progress_observed_at if progress_known else None, freshness=progress_freshness)
    if historical_heartbeat:
        progress.update(historical=True, label='Last observed')
    assigned = (experiment is not None and resource is not None
                and run['resource_id'] in (experiment.assigned_resource_ids
                    if assigned_resource_ids is None else assigned_resource_ids)
                and resource['tpu_name'] == run['tpu_name']
                and resource.get('zone') == run['zone']
                and resource.get('region') in experiment.allowed_regions
                and resource.get('accelerator') in experiment.compatible_accelerators)
    observed_at = run.get('observed_at')
    if 'observation_time' in detail:
        source_time = detail['observation_time']
        if (_recent_evidence(source_time, now=now, window=10**10)
                and _recent_evidence(observed_at, now=now, window=10**10)):
            observed_at = min(source_time, observed_at)
        else:
            observed_at = None
    phase_from_heartbeat = canonical_heartbeat and not isinstance(detail.get('phase'), str)
    phase = heartbeat['phase'] if phase_from_heartbeat else detail.get('phase')
    phase = phase.lower() if isinstance(phase, str) else ''
    preparing = (phase in {'starting', 'loading', 'initializing'}
                 or any(part in phase for part in ('prepar', 'bootstrap', 'download', 'restor', 'validation', 'preflight', 'launch')))
    processes = detail.get('processes')
    evaluator = isinstance(processes, list) and any(
        isinstance(process, dict) and process.get('kind') in {'evaluator', 'inference', 'trainer'}
        for process in processes)
    process_present = isinstance(processes, list) and any(
        isinstance(process, dict) and type(process.get('pid')) is int and process['pid'] > 0
        for process in processes)
    assigned_work = detail.get('assigned_work_active')
    observer = run.get('activity_observer')
    independent_observation = (isinstance(observer, dict)
        and observer.get('source') == 'independent-worker-observer')
    fresh_process_absence = (independent_observation and not observer.get('error')
        and _recent_evidence(observer.get('observed_at'), now=now)
        and _recent_evidence(observed_at, now=now)
        and isinstance(processes, list) and not processes and assigned_work is not True)
    phase_fresh = not phase_from_heartbeat or _recent_evidence(heartbeat['observed_at'], now=now)
    workload_phase = (phase_fresh and (phase in {'production', 'training', 'train', 'optimizer'} if kind == 'training' else
                      phase in {'evaluation-process-running', 'evaluation-running', 'inference', 'inference-running',
                                'generation', 'generating', 'replica-running'})) or evaluator
    if run['state'] == 'SUCCEEDED' and run.get('output_uri') and run.get('output_checksum'):
        activity = _activity('COMPLETED', 'Durable completion recorded for this shard.', observed_at)
    elif run['state'] == 'LOST':
        # Loss is a durable fact about this attempt, even if recovery routing
        # has since moved to another resource. It never declares that TPU idle.
        activity = _activity('WAITING', 'Previous attempt was confirmed lost; waiting for recovery.', observed_at)
        activity['label'] = 'Waiting for recovery'
    elif not assigned or not detail_identity_matches:
        activity = _activity('UNVERIFIED', 'Claim does not match the currently assigned TPU identity.', observed_at)
        activity['label'] = 'Assignment mismatch' if detail_identity_matches else 'Run identity mismatch'
    elif fresh_process_absence and phase in {'no-matching-workload-process', 'generation-process-not-observed'}:
        activity = _activity('WAITING',
            'Fresh worker checks found no process matching this workload claim. The claim remains reserved; this does not establish TPU idleness.', observed_at)
        activity['label'] = 'No workload process observed'
    elif fresh_process_absence and phase in {'generation-complete', 'evaluation-complete-awaiting-controller'}:
        activity = _activity('WAITING',
            'Generation finished and no matching process is present. Controller finalization and durable result verification are still pending; the claim remains reserved.', observed_at)
        activity['label'] = ('Evaluation finished · finalization pending'
                             if phase == 'evaluation-complete-awaiting-controller' else
                             'Generation finished · finalization pending')
    elif fresh_process_absence and phase == 'failed':
        failure = detail.get('runtime_failure')
        reason = 'The workload reported failure and fresh worker checks found no matching process. The claim remains reserved pending controller recovery.'
        if isinstance(failure, str) and failure:
            reason += ' ' + failure[:500]
        activity = _activity('UNVERIFIED', reason, observed_at)
        activity['label'] = 'Workload reported failure'
    elif run['state'] == 'RUNNING' and _recent_evidence(observed_at, now=now):
        changed_at, delta = _heartbeat_change(run, heartbeat, history, now=now) if canonical_heartbeat else (None, None)
        if role in {'replica', 'shared-worker'} or independent_observation:
            changed_at, delta = _replica_change(run, detail, progress, now=now)
        if (canonical_heartbeat and not independent_observation and (progress['completed'] != heartbeat['completed_units']
                                     or progress['total'] != heartbeat['total_units'])):
            delta = None
        if preparing:
            activity = _activity('WAITING', f'Observed phase {phase}; inference/training has not been verified.', observed_at)
            activity['label'] = 'Preparing workload'
        elif (not (process_present or assigned_work is True)
              or not workload_phase):
            activity = _activity('UNVERIFIED', 'Process ownership is fresh, but inference/training phase is not verified.', observed_at)
            activity['label'] = 'Workload phase unconfirmed'
        elif (delta is not None and not historical_heartbeat and assigned_work is not False
              and _recent_evidence(progress['observed_at'], now=now)):
            proof = ' Matching workload owns the TPU devices.' if assigned_work is True else ''
            activity = _activity('PROGRESSING', f'Counter increased by {delta} within the last {PROGRESS_WINDOW_SECONDS}s for this claim.'+proof,
                                 observed_at, last_change_at=changed_at, progress_delta=delta)
        else:
            reason = ('Matching workload owns the TPU devices; no new counter increase observed.' if assigned_work is True else
                      'Fresh workload process is present; TPU-device ownership and new progress are not verified.')
            activity = _activity('ACTIVE_PROCESS', reason,
                                 observed_at, last_change_at=changed_at)
            if assigned_work is True:
                activity['label'] = 'Assigned workload active'
    elif run['state'] == 'UNKNOWN':
        error = detail.get('observation_error')
        activity = _activity('UNVERIFIED',
            str(error)[:500] if isinstance(error, str) and error else
            'The last workload check could not confirm the running process. The existing claim is still reserved.', observed_at)
        activity['label'] = 'Workload check failed'
    elif run['state'] == 'LAUNCHING':
        activity = _activity('UNVERIFIED', 'Launch was requested; waiting for the first workload observation.', observed_at)
        activity['label'] = 'Awaiting first observation'
    else:
        activity = _activity('UNVERIFIED',
            'The latest workload observation is too old to confirm current activity. The existing claim is still reserved.', observed_at)
        activity['label'] = 'Observation stale' if _recent_evidence(observed_at, now=now, window=10**10) else 'Observation unavailable'
        if preparing and _recent_evidence(observed_at, now=now, window=10**10):
            activity['last_known_state'] = 'WAITING'
            activity['label'] = 'Last seen preparing · stale'
        elif (_recent_evidence(observed_at, now=now, window=10**10)
                and (process_present or assigned_work is True) and workload_phase):
            activity['last_known_state'] = 'ACTIVE_PROCESS'
            activity['label'] = 'Last seen active · stale'
    activity['assigned_work_active'] = assigned_work if type(assigned_work) is bool and _recent_evidence(observed_at, now=now) and assigned else None
    if isinstance(observer, dict):
        activity['checked_at'] = observer.get('attempted_at')
        activity['source'] = observer.get('source')
    return {'shard_id': run['shard_id'], 'role': role, 'run_id': run['run_id'],
            'tpu_name': run['tpu_name'], 'resource_id': run['resource_id'], 'zone': run['zone'],
            'state': run['state'], 'created_at': run['created_at'], 'phase': phase or None, 'activity': activity, 'progress': progress,
            'observed_at': observed_at, 'retained_progress': retained,
            'progress_observed_at': progress_observed_at if progress_known else None,
            'progress_freshness': progress_freshness,
            'progress_source': 'historical_heartbeat' if historical_heartbeat else 'canonical_heartbeat' if use_heartbeat_progress else 'external_detail'}


def _shared_inference_status(database: Database, experiment_ids: set[str], *, now: float) -> dict:
    """Read deduplicated durable totals; these are never device-activity evidence."""
    try:
        with (database.root / 'shared-inference-status.json').open() as stream:
            encoded = stream.read(2_000_001)
        if len(encoded) > 2_000_000:
            return {}
        receipt = json.loads(encoded)
        if (not isinstance(receipt, dict) or type(receipt.get('schema_version')) is not int
                or receipt['schema_version'] != 1 or not isinstance(receipt.get('experiments'), dict)
                or _dispatcher_freshness(receipt.get('observed_at'), now=now) == 'unknown'):
            return {}
        result = {}
        for experiment_id, row in receipt['experiments'].items():
            if experiment_id not in experiment_ids or not isinstance(row, dict):
                continue
            counters = ('completed', 'total', 'done_chunks', 'claimed_chunks', 'pending_chunks')
            if (any(type(row.get(key)) is not int or row[key] < 0 for key in counters)
                    or row['total'] != 3840 or row['completed'] > row['total']
                    or row['done_chunks'] + row['claimed_chunks'] + row['pending_chunks'] != 480
                    or row['done_chunks'] * 8 != row['completed']
                    or not isinstance(row.get('sampling_schedule_version'), str)
                    or not row['sampling_schedule_version']
                    or _dispatcher_freshness(row.get('observed_at'), now=now) == 'unknown'
                    or row['observed_at'] > receipt['observed_at']):
                continue
            observed_at = row['observed_at']
            result[experiment_id] = {**row, 'freshness': _dispatcher_freshness(observed_at, now=now)}
        return result
    except (OSError, ValueError, TypeError, RecursionError):
        return {}


def build_snapshot(
    database: Database,
    registry: BoardRegistry,
    *,
    now: float | None = None,
    include_workload_observations: bool = False,
) -> dict:
    now = now or time.time()
    ignored_queues = set(registry.ignored_queues)
    queues: dict[str, dict] = {}
    queue_config_hashes = {}
    queue_errors: list[str] = []
    for row in database.queues():
        if row["name"] in ignored_queues:
            continue
        queue_config_hashes[row['name']] = row['config_hash']
        try:
            queues[row["name"]] = _queue_config(row)
        except BoardError as exc:
            queue_errors.append(str(exc))
            queues[row["name"]] = {
                "name": row["name"], "status": row["status"],
                "updated_at": row["updated_at"], "project": None, "zone": "",
                "region": "", "accelerator": "", "spot": True, "bucket": "",
            }

    observations = database.resource_observations()
    dispatcher, dispatcher_resources = _dispatcher_status(database, now=now)
    resources: list[dict] = []
    for row in database.instances(include_absent=True):
        if row["queue_name"] in ignored_queues:
            continue
        observation = observations.get(row["id"])
        if observation is not None:
            # Evidence and inventory are separate reads: a replacement can
            # occur between them. Never attach old-node evidence to this row.
            try:
                bound = json.loads(observation['identity_json'])
                queue = queues.get(row['queue_name'], {})
                matches = (all(bound[key] == row[key] for key in
                               ('tpu_name', 'generation', 'queue_name'))
                           and all(bound[key] == queue.get(key) for key in
                                   ('project', 'zone', 'accelerator'))
                           and bound['config_hash'] == queue_config_hashes.get(row['queue_name']))
            except (KeyError, TypeError, ValueError):
                matches = False
            if not matches:
                observation = None
        observed_at = observation["observed_at"] if observation else None
        resource = {
            "resource_id": row["id"],
            "queue": row["queue_name"],
            "slot": row["slot"],
            "tpu_name": row["tpu_name"],
            "generation": row["generation"],
            "assignment_identity": database.resource_observation_identity(row['id']),
            "zone": queues.get(row['queue_name'], {}).get('zone'),
            "region": queues.get(row['queue_name'], {}).get('region'),
            "accelerator": queues.get(row['queue_name'], {}).get('accelerator'),
            "jobman_state": row["status"],
            "jobman_updated_at": row["updated_at"],
            "job_id": row["job_id"],
            "job_status": row["job_status"],
            "task_name": row["task_name"],
            "attempt_count": row["attempt_count"],
            "vm_state": observation["vm_state"] if observation else "UNKNOWN",
            "queued_resource_state": (
                observation["queued_resource_state"] if observation else "UNKNOWN"
            ),
            "cloud_observed_at": observed_at,
            "cloud_freshness": freshness(observed_at, now=now),
            "cloud_error": observation["error"] if observation else None,
        }
        resource["cloud_state"] = _effective_cloud_state(
            resource["vm_state"], resource["queued_resource_state"]
        )
        resource["mismatch"] = _mismatch(resource)
        resource["verified_idle"] = _verified_idle(resource)
        resource.update(_resource_autostart(resource, dispatcher, dispatcher_resources, now=now))
        resource['workload_activity'] = _activity('WAITING', 'No matching external workload claim; cloud capacity is not work activity.')
        resources.append(resource)

    jobs: list[dict] = []
    for row in database.jobs(include_archived=False):
        if row["queue_name"] in ignored_queues:
            continue
        seen_at = _workload_seen_at(database, row["id"])
        jobs.append(
            {
                "job_id": row["id"],
                "task_name": row["task_name"],
                "queue": row["queue_name"],
                "status": row["status"],
                "submitted_at": row["submitted_at"],
                "current_resource": row["current_resource"],
                "attempt_count": row["attempt_count"],
                "last_error": row["last_error"],
                "workload_seen_at": seen_at,
                "workload_freshness": freshness(seen_at, now=now),
            }
        )

    jobs_by_id = {job["job_id"]: job for job in jobs}
    resources_by_id = {resource["resource_id"]: resource for resource in resources}
    experiment_states = database.experiment_states()
    heartbeats = database.latest_workload_heartbeats()
    from jobman.external import ExternalRuns
    external_by_experiment = {}
    external_runs_by_experiment = {}
    external_details = {}
    configs_by_id = {experiment.id: experiment for experiment in registry.experiments}
    # Durable automatic/interactive/recovery overrides are identity-bound. Board
    # rendering is not itself launch authorization; runtime adapters recheck.
    routing = {}
    routing_seen = {}
    for name in ('auto-resource-assignments.json', 'training-takeover-assignments.json',
                 'board-resource-assignments.json'):
        path = database.root / name
        if not path.is_file():
            continue
        try:
            entries = json.loads(path.read_text())
            for rid, entry in entries.items():
                if (rid in resources_by_id and entry['experiment_id'] in configs_by_id
                        and database.resource_observation_identity(rid) == entry['identity']
                        and entry.get('observed_at', 0) >= routing_seen.get(rid, -1)):
                    routing[rid] = entry['experiment_id']
                    routing_seen[rid] = entry.get('observed_at', 0)
        except (OSError, ValueError, TypeError, KeyError):
            queue_errors.append('Invalid durable assignment mapping: ' + name)
    effective_assignments = {
        experiment.id: [rid for rid in experiment.assigned_resource_ids
                        if rid not in routing or routing[rid] == experiment.id]
            + [rid for rid, eid in routing.items()
               if eid == experiment.id and rid not in experiment.assigned_resource_ids]
        for experiment in registry.experiments
    }
    shared_inference = _shared_inference_status(database, set(configs_by_id), now=now)
    heartbeat_histories = {experiment.id: _heartbeat_history(database, experiment.id)
                           for experiment in registry.experiments if experiment.id in heartbeats}
    external_runs = ExternalRuns(database).rows()
    if include_workload_observations:
        from jobman.board_activity import merge_workload_observations
        external_runs = merge_workload_observations(database, external_runs, now=now)
    for external in external_runs:
        experiment_id = external['experiment_id']
        external_runs_by_experiment.setdefault(experiment_id, []).append(external)
        previous = external_by_experiment.get(experiment_id)
        external_active = external['state'] in {'LAUNCHING', 'RUNNING', 'UNKNOWN'}
        previous_active = previous is not None and previous['state'] in {
            'LAUNCHING', 'RUNNING', 'UNKNOWN'
        }
        same_activity_preferred = (previous is None or external['shard_id'] == 'seed-0'
                                   or previous['shard_id'] != 'seed-0')
        if (previous is None or (external_active and not previous_active)
                or (external_active == previous_active and same_activity_preferred)):
            external_by_experiment[experiment_id] = external
        # Every live external owner fences its resource, not just the one
        # displayed as the experiment's primary run. Do this before copying
        # assigned_resources so the per-experiment view agrees with the fleet.
        external_resource = resources_by_id.get(external['resource_id'])
        work_detail = _external_work_detail(external, configs_by_id.get(experiment_id), external_resource,
            heartbeats.get(experiment_id), heartbeat_histories.get(experiment_id, []), now=now,
            assigned_resource_ids=effective_assignments.get(experiment_id, []))
        external_details[external['run_id']] = work_detail
        if external_resource and external['state'] in {'LAUNCHING', 'RUNNING', 'UNKNOWN'}:
            external_resource['verified_idle'] = False
            external_resource['external_run_id'] = external['run_id']
            if external_resource['tpu_name'] == external['tpu_name']:
                external_resource['workload_activity'] = {
                    **work_detail['activity'], 'experiment_id': experiment_id,
                    'shard_id': external['shard_id'], 'run_id': external['run_id'],
                }
            else:
                external_resource['workload_activity'] = _activity('UNVERIFIED', 'An active claim belongs to a different TPU identity; no workload association is verified.')
    links_by_experiment: dict[str, list[dict]] = {}
    mapped_jobs: set[str] = set()
    for row in database.experiment_jobs():
        link = dict(row)
        links_by_experiment.setdefault(row["experiment_id"], []).append(link)

    experiment_rows: list[dict] = []
    capacity_requests: list[dict] = []
    for experiment in registry.experiments:
        state = experiment_states.get(experiment.id)
        assigned_resources = []
        effective_ids = effective_assignments[experiment.id]
        for resource_id in effective_ids:
            assigned = resources_by_id.get(resource_id)
            if assigned is None:
                queue_errors.append(f"{experiment.id}: assigned resource not found: {resource_id}")
                continue
            queue = queues.get(assigned["queue"], {})
            if (queue.get("region") not in experiment.allowed_regions
                    or queue.get("accelerator") not in experiment.compatible_accelerators):
                queue_errors.append(f"{experiment.id}: incompatible assigned resource: {resource_id}")
                continue
            assigned["assigned_experiment_id"] = experiment.id
            assigned_resources.append({**assigned, "region": queue.get("region"),
                                       "accelerator": queue.get("accelerator")})
        links = list(links_by_experiment.get(experiment.id, []))
        if not links and experiment.current_job_id:
            legacy_job = jobs_by_id.get(experiment.current_job_id)
            if legacy_job:
                links.append({**legacy_job, "role": "WORKLOAD"})
                mapped_jobs.add(legacy_job["job_id"])
        linked_jobs = []
        for link in links:
            job = jobs_by_id.get(link["job_id"])
            if not job:
                continue
            mapped_jobs.add(job["job_id"])
            linked = {**job, "role": link["role"]}
            linked_jobs.append(linked)
            if link["role"] == "CAPACITY_REQUEST":
                capacity_requests.append(
                    {
                        "experiment_id": experiment.id,
                        "job_id": job["job_id"],
                        "task_name": job["task_name"],
                        "queue": job["queue"],
                        "status": job["status"],
                        "resource_id": job["current_resource"],
                    }
                )
        workload_jobs = [job for job in linked_jobs if job["role"] == "WORKLOAD"]
        job = next(
            (item for item in workload_jobs if item["job_id"] == experiment.current_job_id),
            workload_jobs[-1] if workload_jobs else None,
        )
        external = external_by_experiment.get(experiment.id) if not job else None
        resource = resources_by_id.get(job["current_resource"]) if job else (
            resources_by_id.get(external['resource_id']) if external else None
        )
        heartbeat = heartbeats.get(experiment.id)
        task_kind = _task_kind(experiment)
        unit = 'optimizer_steps' if task_kind == 'training' else 'predictions'
        latest_shard_runs = {run['shard_id']: run for run in external_runs_by_experiment.get(experiment.id, [])}
        shard_details = []
        for shard in database.experiment_shards(experiment.id):
            latest_run = latest_shard_runs.get(shard['shard_id'])
            if latest_run:
                shard_details.append(external_details[latest_run['run_id']])
                continue
            finished = shard['status'] == 'SUCCEEDED'
            shard_details.append({
                'shard_id': shard['shard_id'], 'role': 'replica' if 'replica' in shard['shard_id'] else 'canonical',
                'run_id': None, 'tpu_name': shard['tpu_name'], 'resource_id': shard['resource_id'], 'zone': shard['zone'],
                'state': shard['status'], 'phase': None,
                'activity': _activity('COMPLETED' if finished else 'WAITING',
                    'Shard completion recorded.' if finished else 'No external running-work observation for this shard.', shard['updated_at']),
                'progress': {**_progress(None, None, unit), 'observed_at': None, 'freshness': 'unknown'},
                'observed_at': shard['updated_at'], 'retained_progress': None,
                'progress_observed_at': None, 'progress_freshness': 'unknown', 'progress_source': None,
            })
        canonical_details = [detail for detail in shard_details if detail['role'] == 'canonical']
        current_canonical = [detail for detail in canonical_details
                             if detail['state'] in {'LAUNCHING', 'RUNNING', 'UNKNOWN'}]
        canonical_candidates = current_canonical or canonical_details
        primary_detail = next((detail for detail in current_canonical if detail['shard_id'] == 'seed-0'),
            max(canonical_candidates, key=lambda detail: detail.get('created_at') or 0)
            if canonical_candidates else None)
        if state and state['lifecycle'] == 'COMPLETED':
            activity = _activity('COMPLETED', 'Experiment completion is recorded; replica counters are not added.', state['completed_at'])
        elif primary_detail:
            activity = primary_detail['activity']
        elif heartbeat:
            activity = _activity('UNVERIFIED', 'A heartbeat exists without matching assigned canonical-run identity.', heartbeat['observed_at'])
        else:
            activity = _activity('WAITING', 'No assigned workload activity observed; capacity holds do not count as work.')
        shard_summary = database.experiment_shard_summary(experiment.id)
        shard_progress = shard_summary if shard_summary["total"] else None
        workload_candidates = [
            external['observed_at'] if external else None,
            heartbeat["observed_at"] if heartbeat else None,
            shard_summary["updated_at"] if shard_progress and not external else None,
            job["workload_seen_at"] if job else None,
        ]
        workload_seen_at = max(
            (value for value in workload_candidates if value is not None),
            default=None,
        )
        experiment_rows.append(
            {
                "experiment_id": experiment.id,
                "title": experiment.title,
                "task_kind": task_kind,
                "activity": activity,
                "shard_details": shard_details,
                "dispatcher": dispatcher,
                "assigned_resources": assigned_resources,
                "lifecycle": state["lifecycle"] if state else "ACTIVE",
                "completed_at": state["completed_at"] if state else None,
                "note": state["note"] if state else None,
                "job_id": job["job_id"] if job else None,
                "external_run_id": external['run_id'] if external else None,
                "external_runs": external_runs_by_experiment.get(experiment.id, []),
                "execution_mode": 'external' if external else ('jobman' if job else None),
                "jobman_status": job["status"] if job else (
                    ('EXTERNAL_' + (external['state'] if external['state'] != 'RUNNING'
                     or freshness(external['observed_at'], now=now) == 'fresh' else 'UNVERIFIED'))
                    if external else
                    "MISSING" if experiment.current_job_id and not links else "UNSCHEDULED"
                ),
                "queue": job["queue"] if job else (resource['queue'] if resource else None),
                "resource_id": job["current_resource"] if job else (external['resource_id'] if external else None),
                "cloud_state": resource["cloud_state"] if resource else None,
                "cloud_freshness": resource["cloud_freshness"] if resource else "unknown",
                "workload_seen_at": workload_seen_at,
                "workload_freshness": freshness(workload_seen_at, now=now),
                "phase": external_details[external['run_id']]['phase'] if external else (
                    heartbeat["phase"] if heartbeat else "sharded" if shard_progress else None
                ),
                "progress": (
                    dict(primary_detail['progress'])
                    if external and primary_detail else
                    None if external else
                    {
                        "completed": shard_summary["succeeded"],
                        "total": shard_summary["total"],
                    }
                    if shard_progress and not external else
                    {
                        "completed": heartbeat["completed_units"],
                        "total": heartbeat["total_units"],
                    }
                    if heartbeat and (
                        heartbeat["completed_units"] is not None
                        or heartbeat["total_units"] is not None
                    ) else None
                ),
                "shards": shard_progress,
                "heartbeat_detail": heartbeat["detail"] if heartbeat else None,
                "jobs": linked_jobs,
            }
        )
        shared = shared_inference.get(experiment.id)
        shared_workers = [detail for detail in shard_details if detail['role'] == 'shared-worker']
        if task_kind == 'inference' and (shared is not None or shared_workers):
            row = experiment_rows[-1]
            row['shared_inference'] = shared
            row['progress'] = ({**_progress(shared['completed'], shared['total'], unit),
                                'observed_at': shared['observed_at'], 'freshness': shared['freshness'],
                                'historical': shared['freshness'] != 'fresh',
                                'source': 'shared-deduplicated-ledger'} if shared else None)
            candidates = [detail['activity'] for detail in shared_workers
                          if detail['activity'].get('assigned_work_active') is True
                          and detail['activity']['state'] in {'PROGRESSING', 'ACTIVE_PROCESS'}]
            if shared and shared['freshness'] == 'fresh' and candidates:
                row['activity'] = dict(max(candidates, key=lambda item: (
                    item['state'] == 'PROGRESSING', item.get('observed_at') or 0)))
            else:
                row['activity'] = _activity('UNVERIFIED',
                    'Shared durable totals are not evidence of an active assigned worker.',
                    shared['observed_at'] if shared else None)
            row['phase'] = 'shared-shard-inference'
        # Terminal experiment state takes precedence over historical worker activity.
        if state and state['lifecycle'] == 'COMPLETED':
            experiment_rows[-1]['activity'] = _activity(
                'COMPLETED', 'Experiment completion is recorded; no active worker is required.',
                state['completed_at'])
        if state and state['lifecycle'] == 'COMPLETED' and experiment_rows[-1]['progress'] is not None:
            final_progress = experiment_rows[-1]['progress']
            full_count = (type(final_progress.get('total')) is int
                          and final_progress.get('completed') == final_progress['total'])
            final_progress.update(unit=unit, observed_at=heartbeat['observed_at'] if heartbeat else state['completed_at'],
                                  freshness='final' if full_count else 'stale',
                                  label='Final result' if full_count else 'Last observed', historical=not full_count)

    unclassified_jobs: list[dict] = []
    for job in jobs:
        if job["status"] not in _BOARD_JOB_STATES:
            continue
        if job["job_id"] in mapped_jobs:
            continue
        resource = resources_by_id.get(job["current_resource"])
        awaiting_capacity = bool(
            job["status"] == "PROVISIONING"
            and resource
            and resource["jobman_state"] == "PROVISIONING"
        )
        target = capacity_requests if (
            _looks_like_capacity_request(job["task_name"]) or awaiting_capacity
        ) else unclassified_jobs
        target.append(
            {
                "experiment_id": None,
                "job_id": job["job_id"],
                "task_name": job["task_name"],
                "queue": job["queue"],
                "status": job["status"],
                "resource_id": job["current_resource"],
            }
        )

    for request in capacity_requests:
        queue = queues.get(request["queue"], {})
        resource = resources_by_id.get(request["resource_id"])
        request["region"] = queue.get("region") or "unknown"
        request["accelerator_type"] = queue.get("accelerator") or "unknown"
        request["resource_state"] = resource["jobman_state"] if resource else None
        request["cloud_state"] = resource["cloud_state"] if resource else None
        request["cloud_freshness"] = (
            resource["cloud_freshness"] if resource else "unknown"
        )
        request["cloud_error"] = resource["cloud_error"] if resource else None
    capacity_requests.sort(
        key=lambda request: (
            request["region"],
            request["accelerator_type"],
            request["queue"],
            request["job_id"],
        )
    )
    capacity_request_groups: list[dict] = []
    for request in capacity_requests:
        group_key = (request["region"], request["accelerator_type"])
        if not capacity_request_groups or (
            capacity_request_groups[-1]["region"],
            capacity_request_groups[-1]["accelerator_type"],
        ) != group_key:
            capacity_request_groups.append(
                {
                    "region": request["region"],
                    "accelerator_type": request["accelerator_type"],
                    "count": 0,
                    "requests": [],
                }
            )
        capacity_request_groups[-1]["requests"].append(request)
        capacity_request_groups[-1]["count"] += 1

    # Reservations describe routing/ownership. Only fresh worker/device evidence
    # describes physical occupancy, and no display decision releases a claim.
    worker_rows, worker_error = _worker_observation_rows(database, now=now)
    explicit_roles = {}
    for experiment_id, links in links_by_experiment.items():
        for link in links:
            previous = explicit_roles.get(link['job_id'])
            if previous is None or link['role'] != 'CAPACITY_REQUEST':
                explicit_roles[link['job_id']] = (link['role'], experiment_id)
    capacity_by_job = {request['job_id']: request for request in capacity_requests}
    for resource in resources:
        job_id = resource['job_id']
        role, owner_experiment = explicit_roles.get(job_id, (None, None))
        reservation = {'kind': 'NONE', 'label': 'Unreserved', 'job_id': job_id,
                       'experiment_id': owner_experiment or resource.get('assigned_experiment_id'),
                       'run_id': resource.get('external_run_id'), 'confirmed': True}
        if resource.get('external_run_id'):
            reservation.update(kind='EXTERNAL_RUN', label='External workload claim',
                               experiment_id=resource['workload_activity'].get('experiment_id'))
        elif job_id and role == 'CAPACITY_REQUEST':
            reservation.update(kind='CAPACITY_HOLD', label='Capacity hold')
        elif job_id and role:
            reservation.update(kind='WORKLOAD', label='Workload job')
        elif job_id and job_id in capacity_by_job and _looks_like_capacity_request(resource['task_name'] or ''):
            reservation.update(kind='CAPACITY_HOLD', label='Capacity hold · inferred from name', confirmed=False)
        elif job_id:
            reservation.update(kind='UNKNOWN', label='Unverified job owner', confirmed=False)
        elif resource.get('assigned_experiment_id'):
            reservation.update(kind='ASSIGNMENT', label='Experiment assignment')
        if reservation['kind'] == 'CAPACITY_HOLD' and not reservation['confirmed']:
            from jobman.board_capacity import capacity_script_sha256
            if capacity_script_sha256(database, resource):
                reservation.update(confirmed=True, label='Verified capacity hold', source='current-job-script')
        resource['reservation'] = reservation
        resource['worker_observation'] = _resource_worker_observation(resource, worker_rows, worker_error, now=now)
        if not resource.get('external_run_id'):
            worker = resource['worker_observation']
            if worker['state'] == 'ACTIVE':
                resource['workload_activity'] = _activity('ACTIVE_PROCESS', worker['reason'], worker['observed_at'])
                resource['workload_activity']['label'] = 'Worker processes observed'
            elif worker['state'] == 'IDLE':
                resource['workload_activity'] = _activity('WAITING', worker['reason'], worker['observed_at'])
                resource['workload_activity']['label'] = 'Workers idle'
            else:
                resource['workload_activity'] = _activity('UNVERIFIED', worker['reason'], worker['observed_at'])
        resource['verified_idle'] = _verified_idle(resource)
        resource['availability'] = _resource_availability(resource, now=now)
    # Assigned resources are copies created while routing was resolved. Keep
    # evidence identical in experiment cards, fleet rows, and inspections.
    for experiment in experiment_rows:
        for assigned in experiment['assigned_resources']:
            current = resources_by_id[assigned['resource_id']]
            for key in ('availability', 'reservation', 'worker_observation', 'verified_idle', 'workload_activity'):
                assigned[key] = current[key]

    counts: dict[str, int] = {}
    for resource in resources:
        counts[resource["jobman_state"]] = counts.get(resource["jobman_state"], 0) + 1
    mismatches = [resource for resource in resources if resource["mismatch"]]
    unknown = [
        resource for resource in resources
        if resource["cloud_freshness"] == "unknown" or resource["cloud_error"]
    ]
    availability = build_availability_tracker(
        registry,
        queues=list(queues.values()),
        resources=resources,
        capacity_requests=capacity_requests,
        now=now,
    )
    from jobman.board_capacity_status import read_capacity_status
    capacity_status = read_capacity_status(database.root, resources, now=time.time())
    return {
        "generated_at": now,
        "capacity_status": capacity_status,
        "dispatcher": dispatcher,
        "queues": list(queues.values()),
        "resources": resources,
        "jobs": jobs,
        "experiments": experiment_rows,
        "capacity_requests": capacity_requests,
        "capacity_request_groups": capacity_request_groups,
        "availability": availability,
        "unclassified_jobs": unclassified_jobs,
        "fleet": {
            "resource_slots": len(resources),
            "jobman_states": counts,
            "cloud_ready": sum(
                resource["cloud_freshness"] == "fresh"
                and not resource["cloud_error"]
                and resource["vm_state"] in _READY_VM_STATES
                for resource in resources
            ),
            "verified_idle": sum(resource["verified_idle"] for resource in resources),
            "availability_states": _counts(resource["availability"]["state"] for resource in resources),
            "observed_active": sum(resource["availability"]["state"] == "ACTIVE" for resource in resources),
            "idle_reserved": sum(resource["availability"]["state"] == "IDLE"
                                 and resource["reservation"]["kind"] != "NONE" for resource in resources),
            "needs_verification": sum(resource["availability"]["state"] == "UNKNOWN" for resource in resources),
            "observations": {
                "cloud": _counts(resource["cloud_freshness"] for resource in resources),
                "workers": _counts(resource["worker_observation"]["freshness"] for resource in resources),
                "cloud_errors": sum(bool(resource["cloud_error"]) for resource in resources),
                "worker_receipt_error": worker_error,
            },
            "mismatches": len(mismatches),
            "unknown_cloud_state": len(unknown),
        },
        "errors": queue_errors,
    }


def reconcile(
    database: Database,
    *,
    probe: CloudProbe | None = None,
    queue_names: set[str] | None = None,
    ignored_queue_names: set[str] | None = None,
    now: float | None = None,
    max_workers: int = 8,
) -> list[dict]:
    """Refresh exact states using only the Cloud TPU API."""
    with _reconciliation_lock(database):
        return _reconcile_locked(
            database,
            probe=probe,
            queue_names=queue_names,
            ignored_queue_names=ignored_queue_names,
            now=now,
            max_workers=max_workers,
        )


@contextmanager
def _reconciliation_lock(database: Database):
    path = database.root / "control-board-reconcile.lock"
    with path.open("a+") as handle:
        os.chmod(path, 0o600)
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BoardError("control-board reconciliation is already running") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _reconcile_locked(
    database: Database,
    *,
    probe: CloudProbe | None,
    queue_names: set[str] | None,
    ignored_queue_names: set[str] | None,
    now: float | None,
    max_workers: int,
) -> list[dict]:
    probe = probe or CloudProbe()
    fixed_observed_at = now
    queues = {}
    for row in database.queues():
        if ignored_queue_names and row["name"] in ignored_queue_names:
            continue
        if queue_names and row["name"] not in queue_names:
            continue
        queues[row["name"]] = _queue_config(row)
    rows = [
        row for row in database.instances(include_absent=True)
        if row["queue_name"] in queues
    ]
    grouped: dict[tuple[str | None, str, str], list] = {}
    probe_identities = {}
    for row in rows:
        queue = queues[row["queue_name"]]
        identity = database.resource_observation_identity(row['id'])
        if (identity is None
                or any(identity[key] != row[key] for key in ('tpu_name', 'generation', 'queue_name'))
                or any(identity[key] != queue[key] for key in ('project', 'zone', 'accelerator'))):
            continue
        probe_identities[row['id']] = identity
        key = (queue["project"], queue["zone"], row["tpu_name"])
        grouped.setdefault(key, []).append(row)

    recorded: list[dict] = []

    def publish(key, observation: CloudObservation) -> None:
        # Publish each finished observation immediately. A slow or
        # interrupted fleet pass must not withhold already observed state.
        # Only failed reads need the prior same-identity observation; its
        # original timestamp remains authoritative while the error is shown.
        previous_observations = database.resource_observations() if observation.error else {}
        completed = []
        for row in grouped[key]:
            payload = {"resource_id": row["id"], **asdict(observation)}
            previous = previous_observations.get(row["id"])
            if previous is not None:
                payload.update(
                    vm_state=previous["vm_state"],
                    queued_resource_state=previous["queued_resource_state"],
                    observed_at=previous["observed_at"],
                )
            completed.append({**payload, 'expected_identity': probe_identities[row['id']]})
            recorded.append(payload)
        # The transaction rejects stale or replaced-resource observations,
        # including replacements made while this probe was in flight.
        database.record_resource_observations(completed)

    def failed(exc: Exception) -> CloudObservation:
        return CloudObservation(
            vm_state="UNKNOWN", queued_resource_state="UNKNOWN",
            observed_at=fixed_observed_at or time.time(), error=str(exc),
        )

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        if hasattr(probe, "observe_zone"):
            # One VM list and one queued-resource list per zone, instead of a
            # describe pair per registered resource (most of which are absent).
            zones: dict[tuple[str | None, str], list[tuple]] = {}
            for key in grouped:
                zones.setdefault(key[:2], []).append(key)
            futures = {
                executor.submit(
                    probe.observe_zone,
                    names=[key[2] for key in keys],
                    zone=zone,
                    project=project,
                    observed_at=fixed_observed_at,
                ): keys
                for (project, zone), keys in zones.items()
            }
            for future in as_completed(futures):
                keys = futures[future]
                try:
                    observations = future.result()
                except Exception as exc:
                    observations = {key[2]: failed(exc) for key in keys}
                for key in keys:
                    publish(key, observations.get(key[2]) or failed(RuntimeError("zone listing omitted resource")))
        else:
            futures = {
                executor.submit(
                    probe.observe,
                    name=name,
                    zone=zone,
                    project=project,
                    observed_at=fixed_observed_at,
                ): (project, zone, name)
                for project, zone, name in grouped
            }
            for future in as_completed(futures):
                try:
                    observation = future.result()
                except Exception as exc:
                    observation = failed(exc)
                publish(futures[future], observation)
    return sorted(recorded, key=lambda item: item["resource_id"])


def _bucket_local(observation: BucketObservation, region: str) -> tuple[bool, str]:
    if observation.error:
        return False, f"BUCKET_UNKNOWN:{observation.bucket}:{observation.error}"
    if observation.location_type != "REGION":
        return False, f"BUCKET_NOT_SINGLE_REGION:{observation.bucket}:{observation.location_type}"
    if observation.location != region:
        return False, (
            f"BUCKET_REGION_MISMATCH:{observation.bucket}:"
            f"{observation.location}!={region}"
        )
    return True, "LOCAL"


def recommend_placements(
    database: Database,
    registry: BoardRegistry,
    experiment_id: str,
    *,
    cloud_probe: CloudProbe | None = None,
    bucket_probe: BucketProbe | None = None,
    now: float | None = None,
) -> dict:
    """Return verified candidates without submitting, leasing, or copying."""
    now = now or time.time()
    experiment = registry.experiment(experiment_id)
    eligible_queue_names: set[str] = set()
    queue_configs: dict[str, dict] = {}
    rejections: list[dict] = []

    for row in database.queues():
        if row["name"] in registry.ignored_queues:
            continue
        try:
            queue = _queue_config(row)
        except BoardError as exc:
            rejections.append({"queue": row["name"], "reason": str(exc)})
            continue
        queue_configs[row["name"]] = queue
        if queue["accelerator"] not in experiment.compatible_accelerators:
            rejections.append({"queue": row["name"], "reason": "INCOMPATIBLE_ACCELERATOR"})
            continue
        if queue["region"] not in experiment.allowed_regions:
            rejections.append({"queue": row["name"], "reason": "REGION_NOT_ALLOWED"})
            continue
        if experiment.artifact_buckets and queue["region"] not in experiment.artifact_buckets:
            rejections.append({"queue": row["name"], "reason": "ARTIFACTS_NOT_LOCAL"})
            continue
        eligible_queue_names.add(row["name"])

    if eligible_queue_names:
        reconcile(
            database,
            probe=cloud_probe,
            queue_names=eligible_queue_names,
            ignored_queue_names=set(registry.ignored_queues),
            now=now,
        )
    snapshot = build_snapshot(database, registry, now=now)
    resources_by_queue: dict[str, list[dict]] = {}
    for resource in snapshot["resources"]:
        resources_by_queue.setdefault(resource["queue"], []).append(resource)

    bucket_probe = bucket_probe or BucketProbe()
    bucket_cache: dict[tuple[str | None, str], BucketObservation] = {}
    candidates: list[dict] = []
    for queue_name in sorted(eligible_queue_names):
        queue = queue_configs[queue_name]
        required_buckets = [queue["bucket"]]
        required_buckets.extend(experiment.artifact_buckets.get(queue["region"], []))
        required_buckets = sorted({bucket for bucket in required_buckets if bucket})
        locality_errors = []
        for bucket in required_buckets:
            key = (queue["project"], bucket)
            if key not in bucket_cache:
                bucket_cache[key] = bucket_probe.observe(
                    bucket=bucket, project=queue["project"], observed_at=now
                )
            local, reason = _bucket_local(bucket_cache[key], queue["region"])
            if not local:
                locality_errors.append(reason)
        if locality_errors:
            rejections.append({"queue": queue_name, "reason": ";".join(locality_errors)})
            continue

        queue_candidates = 0
        for resource in resources_by_queue.get(queue_name, []):
            if resource["job_id"] or resource["mismatch"] or resource["cloud_error"]:
                continue
            if resource["verified_idle"]:
                availability = "VERIFIED_WARM"
                score = 0
            elif (
                resource["jobman_state"] == "ABSENT"
                and resource["cloud_freshness"] == "fresh"
                and resource["vm_state"] == "NOT_FOUND"
                and resource["queued_resource_state"] == "NOT_FOUND"
            ):
                availability = "VERIFIED_COLD"
                score = 100
            else:
                continue
            queue_candidates += 1
            candidates.append(
                {
                    "queue": queue_name,
                    "resource_id": resource["resource_id"],
                    "tpu_name": resource["tpu_name"],
                    "accelerator": queue["accelerator"],
                    "region": queue["region"],
                    "availability": availability,
                    "score": score,
                    "buckets": required_buckets,
                }
            )
        if not queue_candidates:
            rejections.append({"queue": queue_name, "reason": "NO_VERIFIED_FREE_SLOT"})

    candidates.sort(
        key=lambda item: (
            item["score"],
            experiment.compatible_accelerators.index(item["accelerator"]),
            experiment.allowed_regions.index(item["region"]),
            item["queue"],
            item["resource_id"],
        )
    )
    return {
        "experiment_id": experiment.id,
        "generated_at": now,
        "candidates": candidates,
        "rejections": rejections,
        "gcs_operations": {
            "class_a": 0,
            "class_b_bucket_metadata_reads": len(bucket_cache),
        },
        "mutation_performed": False,
    }
