import json
import os
import shutil
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf


DEFAULT_MIN_FREE_BYTES = 1 * 1024 * 1024 * 1024


class DiskFullError(OSError):
    """Raised before overwriting state when the target filesystem is too full."""


def _min_free_bytes() -> int:
    raw = os.environ.get("JOBMAN_MIN_FREE_BYTES")
    if not raw:
        return DEFAULT_MIN_FREE_BYTES
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_MIN_FREE_BYTES


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%S")


def ensure_free_space(path: Path, min_free_bytes: int = None) -> None:
    path = Path(path)
    target = path if path.exists() and path.is_dir() else path.parent
    target.mkdir(parents=True, exist_ok=True)
    required = _min_free_bytes() if min_free_bytes is None else min_free_bytes
    usage = shutil.disk_usage(target)
    if usage.free < required:
        raise DiskFullError(
            f"Refusing to write {path}: only {usage.free} bytes free "
            f"(< {required} required)"
        )


def backup_path(path: Path) -> Path:
    return Path(str(path) + ".bak")


def atomic_write_bytes(path: Path, data: bytes, *, make_backup: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_space(path)

    bak = backup_path(path)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

    if make_backup and path.exists():
        shutil.copy2(path, bak)

    os.replace(tmp, path)
    try:
        dir_fd = os.open(str(path.parent), os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def atomic_write_text(path: Path, text: str, *, make_backup: bool = True) -> None:
    atomic_write_bytes(path, text.encode("utf-8"), make_backup=make_backup)


def atomic_write_json(path: Path, value, *, make_backup: bool = True) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n", make_backup=make_backup)


def atomic_save_omegaconf(path: Path, value, *, make_backup: bool = True) -> None:
    cfg = value if OmegaConf.is_config(value) else OmegaConf.create(value)
    text = OmegaConf.to_yaml(cfg)
    atomic_write_text(path, text, make_backup=make_backup)


def _preserve_corrupt(path: Path, logger=None) -> Path:
    corrupt = Path(str(path) + f".corrupt-{_timestamp()}")
    try:
        os.replace(path, corrupt)
        if logger:
            logger.error(f"Preserved corrupt state file {path} -> {corrupt}")
    except OSError as e:
        if logger:
            logger.error(f"Could not preserve corrupt state file {path}: {e}")
    return corrupt


def load_json_recover(path: Path, default=None, logger=None):
    path = Path(path)
    if not path.exists():
        return {} if default is None else default
    try:
        return json.loads(path.read_text())
    except Exception as e:
        if logger:
            logger.error(f"Failed to load JSON state {path}: {e}")
        _preserve_corrupt(path, logger)
        bak = backup_path(path)
        if bak.exists():
            try:
                value = json.loads(bak.read_text())
                atomic_write_json(path, value, make_backup=False)
                if logger:
                    logger.warning(f"Recovered {path} from backup {bak}")
                return value
            except Exception as e2:
                if logger:
                    logger.error(f"Backup JSON state {bak} is also unreadable: {e2}")
        return {} if default is None else default


def load_yaml_recover(path: Path, default=None, logger=None):
    path = Path(path)
    if not path.exists():
        return {} if default is None else default
    try:
        cfg = OmegaConf.load(path)
        return OmegaConf.to_container(cfg, resolve=True) or {}
    except Exception as e:
        if logger:
            logger.error(f"Failed to load YAML state {path}: {e}")
        _preserve_corrupt(path, logger)
        bak = backup_path(path)
        if bak.exists():
            try:
                cfg = OmegaConf.load(bak)
                value = OmegaConf.to_container(cfg, resolve=True) or {}
                atomic_save_omegaconf(path, value, make_backup=False)
                if logger:
                    logger.warning(f"Recovered {path} from backup {bak}")
                return value
            except Exception as e2:
                if logger:
                    logger.error(f"Backup YAML state {bak} is also unreadable: {e2}")
        return {} if default is None else default
