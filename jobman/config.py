from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ConfigError(ValueError):
    """Raised when a v4 configuration is unsafe or invalid."""


_DURATION_RE = re.compile(r"^(?P<value>[0-9]+)(?P<unit>[smhd])$")
_NAME_RE = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
_RUNTIME_ENV = {
    "JOBMAN_CHECKPOINT_DIR",
    "JOB_ID",
    "ATTEMPT",
    "TPU_NAME",
    "TPU_ZONE",
    "TPU_WORKER_COUNT",
    "BUCKET_MOUNT",
    "JOBMAN_QUEUE_NAME",
    "JOBMAN_STATE_DIR",
    "JOBMAN_SNAPSHOT_DIR",
}
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def parse_duration(value: str) -> int:
    match = _DURATION_RE.fullmatch(str(value).strip())
    if not match:
        raise ConfigError(f"invalid duration {value!r}; use an integer followed by s, m, h, or d")
    amount = int(match.group("value"))
    multiplier = {"s": 1, "m": 60, "h": 3600, "d": 86400}[match.group("unit")]
    return amount * multiplier


def infer_num_workers(accelerator: str) -> int:
    match = re.fullmatch(r"v(?P<version>[0-9]+)(?P<variant>[a-z]*)-(?P<chips>[0-9]+)", accelerator.lower())
    if not match:
        raise ConfigError(f"invalid TPU accelerator {accelerator!r}")
    version = int(match.group("version"))
    variant = match.group("variant")
    chips = int(match.group("chips"))
    if version in (2, 3, 4):
        chips_per_worker = 8
    elif version == 5:
        chips_per_worker = 8 if variant == "p" else 4
    elif version == 6:
        chips_per_worker = 8 if chips <= 8 else 4
    else:
        raise ConfigError(f"unsupported TPU accelerator {accelerator!r}")
    return math.ceil(chips / chips_per_worker)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TPUConfig(StrictModel):
    project: str | None = None
    zone: str = Field(min_length=3)
    accelerator: str = Field(min_length=3)
    runtime_version: str = Field(min_length=1)
    spot: bool = True

    @field_validator("accelerator")
    @classmethod
    def validate_accelerator(cls, value: str) -> str:
        infer_num_workers(value)
        return value


class StorageConfig(StrictModel):
    bucket: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]+$")
    mount: str

    @field_validator("mount")
    @classmethod
    def validate_mount(cls, value: str) -> str:
        if any(character.isspace() for character in value):
            raise ValueError("storage.mount must not contain whitespace")
        path = Path(value)
        if not path.is_absolute() or path in (Path("/"), Path("/home"), Path("/tmp")):
            raise ValueError("storage.mount must be a safe absolute subdirectory")
        if ".." in path.parts:
            raise ValueError("storage.mount must not contain '..'")
        return str(path)


class RemoteFile(StrictModel):
    source: str
    destination: str
    mode: str = Field(default="0600", pattern=r"^0[0-7]{3}$")

    @field_validator("destination")
    @classmethod
    def validate_destination(cls, value: str) -> str:
        if any(character.isspace() for character in value):
            raise ValueError("remote destination must not contain whitespace")
        if not (value.startswith("/") or value.startswith("~/")):
            raise ValueError("remote destination must be absolute or start with '~/'")
        if ".." in Path(value).parts:
            raise ValueError("remote destination must not contain '..'")
        return value


class RemoteConfig(StrictModel):
    user: str = Field(min_length=1)
    ssh_key: str | None = None
    files: list[RemoteFile] = Field(default_factory=list)


WorkerSelection = Literal["all"] | list[int]


class BootstrapStep(StrictModel):
    script: str
    workers: WorkerSelection = "all"


EnvironmentValue = str | int | float | bool


class QueueConfig(StrictModel):
    version: Literal[4]
    name: str = Field(pattern=_NAME_RE)
    capacity: int = Field(default=1, ge=1, le=64)
    resource_name_prefix: str | None = Field(default=None, pattern=_NAME_RE)
    resource_index_start: int = Field(default=1, ge=1)
    idle_timeout: str = "10m"
    prepare_retries: int = Field(default=3, ge=0, le=20)
    tpu: TPUConfig
    storage: StorageConfig
    remote: RemoteConfig
    environment: dict[str, EnvironmentValue] = Field(default_factory=dict)
    bootstrap: list[BootstrapStep] = Field(default_factory=list)

    @field_validator("idle_timeout")
    @classmethod
    def validate_idle_timeout(cls, value: str) -> str:
        parse_duration(value)
        return value

    @model_validator(mode="after")
    def validate_workers(self) -> "QueueConfig":
        count = infer_num_workers(self.tpu.accelerator)
        for step in self.bootstrap:
            if step.workers != "all":
                if not step.workers:
                    raise ValueError("bootstrap workers must not be empty")
                if len(step.workers) != len(set(step.workers)):
                    raise ValueError("bootstrap workers must not contain duplicates")
                if any(worker < 0 or worker >= count for worker in step.workers):
                    raise ValueError(f"bootstrap worker index must be in [0, {count - 1}]")
        reserved = set(self.environment) & _RUNTIME_ENV
        if reserved:
            raise ValueError(f"queue environment uses reserved runtime variables: {sorted(reserved)}")
        invalid = [key for key in self.environment if not _ENV_NAME_RE.fullmatch(key)]
        if invalid:
            raise ValueError(f"invalid queue environment variable names: {sorted(invalid)}")
        return self


class SourceConfig(StrictModel):
    repo: str = Field(min_length=1)
    ref: str = Field(min_length=1)


class PreinstalledSourceConfig(StrictModel):
    """Explicitly use a worker-local runtime verified by the workload script."""

    mode: Literal["preinstalled"]


class RunConfig(StrictModel):
    script: str
    args: list[str] = Field(default_factory=list)
    workers: WorkerSelection = Field(default_factory=lambda: [0])


class ControllerConfig(StrictModel):
    """A controller-host workload supervised alongside the remote task."""

    script: str
    args: list[str] = Field(default_factory=list)
    restart: Literal["never", "on-failure", "always"] = "on-failure"
    restart_delay: str = "30s"
    max_restarts: int | None = Field(default=None, ge=0)

    @field_validator("restart_delay")
    @classmethod
    def validate_restart_delay(cls, value: str) -> str:
        parse_duration(value)
        return value


class HFCheckpoint(StrictModel):
    """An explicitly published checkpoint, pinned to immutable public artifacts."""
    repo_id: str
    revision: str
    manifest: str
    manifest_sha256: str

    @model_validator(mode="after")
    def validate_reference(self):
        from jobman.hf_transfer import validate_reference
        validate_reference(self.model_dump())
        return self


class HFLatestCheckpoint(StrictModel):
    """Resolve the latest completed full-state checkpoint for each attempt."""
    mode: Literal["latest"]
    repo_id: str
    experiment_id: str

    @model_validator(mode="after")
    def validate_selector(self):
        from jobman.hf_transfer import validate_latest_selector
        validate_latest_selector(self.model_dump())
        return self


class TaskConfig(StrictModel):
    version: Literal[4]
    name: str = Field(pattern=_NAME_RE)
    retry_for: str
    source: SourceConfig | PreinstalledSourceConfig
    environment: dict[str, EnvironmentValue] = Field(default_factory=dict)
    run: RunConfig
    controller: ControllerConfig | None = None
    hf_checkpoint: HFCheckpoint | HFLatestCheckpoint | None = None

    @field_validator("retry_for")
    @classmethod
    def validate_retry_for(cls, value: str) -> str:
        if parse_duration(value) <= 0:
            raise ValueError("retry_for must be greater than zero")
        return value

    @model_validator(mode="after")
    def validate_runtime_fields(self) -> "TaskConfig":
        reserved = set(self.environment) & _RUNTIME_ENV
        if reserved:
            raise ValueError(f"task environment uses reserved runtime variables: {sorted(reserved)}")
        invalid = [key for key in self.environment if not _ENV_NAME_RE.fullmatch(key)]
        if invalid:
            raise ValueError(f"invalid task environment variable names: {sorted(invalid)}")
        if self.run.workers != "all" and not self.run.workers:
            raise ValueError("run.workers must not be empty")
        if self.run.workers != "all" and len(self.run.workers) != len(set(self.run.workers)):
            raise ValueError("run.workers must not contain duplicates")
        return self


class ManifestEntry(StrictModel):
    id: str = Field(pattern=_NAME_RE)
    file: str
    needs: list[str] = Field(default_factory=list)


class ManifestConfig(StrictModel):
    version: Literal[4]
    tasks: list[ManifestEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_graph(self) -> "ManifestConfig":
        ids = [entry.id for entry in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("manifest task ids must be unique")
        known = set(ids)
        graph = {entry.id: entry.needs for entry in self.tasks}
        for task_id, needs in graph.items():
            unknown = set(needs) - known
            if unknown:
                raise ValueError(f"task {task_id!r} has unknown dependencies: {sorted(unknown)}")
            if task_id in needs:
                raise ValueError(f"task {task_id!r} cannot depend on itself")

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: str) -> None:
            if node in visiting:
                raise ValueError("manifest dependencies contain a cycle")
            if node in visited:
                return
            visiting.add(node)
            for dependency in graph[node]:
                visit(dependency)
            visiting.remove(node)
            visited.add(node)

        for node in graph:
            visit(node)
        return self


@dataclass(frozen=True)
class LoadedQueue:
    config: QueueConfig
    path: Path
    bootstrap_scripts: tuple[Path, ...]
    remote_sources: tuple[Path, ...]


@dataclass(frozen=True)
class LoadedTask:
    config: TaskConfig
    path: Path
    script: Path
    controller_script: Path | None


@dataclass(frozen=True)
class SubmissionEntry:
    submission_id: str
    task: LoadedTask
    needs: tuple[str, ...]


def _load_yaml(path: Path) -> dict:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    text = path.read_text()
    try:
        for event in yaml.parse(text):
            if getattr(event, "anchor", None):
                raise ConfigError(f"YAML anchors and aliases are not supported: {path}")
        value = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"configuration must be a YAML mapping: {path}")
    return value


def _resolve_file(base: Path, value: str, label: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise ConfigError(f"{label} not found: {path}")
    return path


def load_queue(path: str | Path) -> LoadedQueue:
    resolved = Path(path).expanduser().resolve()
    try:
        config = QueueConfig.model_validate(_load_yaml(resolved))
    except Exception as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(f"invalid queue config {resolved}: {exc}") from exc
    base = resolved.parent
    scripts = tuple(_resolve_file(base, step.script, "bootstrap script") for step in config.bootstrap)
    sources = tuple(_resolve_file(base, item.source, "remote file") for item in config.remote.files)
    if config.remote.ssh_key:
        _resolve_file(base, config.remote.ssh_key, "SSH key")
    return LoadedQueue(config, resolved, scripts, sources)


def load_task(path: str | Path, *, num_workers: int | None = None) -> LoadedTask:
    resolved = Path(path).expanduser().resolve()
    try:
        config = TaskConfig.model_validate(_load_yaml(resolved))
    except Exception as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(f"invalid task config {resolved}: {exc}") from exc
    if num_workers is not None and config.run.workers != "all":
        if any(worker < 0 or worker >= num_workers for worker in config.run.workers):
            raise ConfigError(f"task worker index must be in [0, {num_workers - 1}]: {resolved}")
    script = _resolve_file(resolved.parent, config.run.script, "task script")
    controller_script = None
    if config.controller is not None:
        controller_script = _resolve_file(
            resolved.parent, config.controller.script, "controller script"
        )
    return LoadedTask(config, resolved, script, controller_script)


def load_submission(path: str | Path, *, num_workers: int) -> list[SubmissionEntry]:
    resolved = Path(path).expanduser().resolve()
    raw = _load_yaml(resolved)
    if "tasks" not in raw:
        task = load_task(resolved, num_workers=num_workers)
        return [SubmissionEntry(task.config.name, task, ())]
    try:
        manifest = ManifestConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigError(f"invalid manifest {resolved}: {exc}") from exc
    entries: list[SubmissionEntry] = []
    for item in manifest.tasks:
        task_path = _resolve_file(resolved.parent, item.file, "task file")
        task = load_task(task_path, num_workers=num_workers)
        entries.append(SubmissionEntry(item.id, task, tuple(item.needs)))
    return entries
