from __future__ import annotations

import re


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", value.lower()).strip("-")
    if not slug:
        raise ValueError("user name must contain at least one letter or number")
    return slug


def with_user_prefix(user: str, name: str) -> str:
    """Prefix a durable Jobman name with the queue's remote user exactly once."""
    prefix = _slug(user)
    if name.lower().startswith(f"{prefix}-"):
        return name
    return f"{prefix}-{name}"


def tpu_resource_name(
    user: str,
    queue_name: str,
    slot: int,
    *,
    index_start: int = 1,
    resource_name_prefix: str | None = None,
) -> str:
    """Build a GCP-safe, user-prefixed queued-resource/TPU name."""
    if index_start < 1:
        raise ValueError("resource index start must be positive")
    prefix = _slug(user)
    queue = _slug(resource_name_prefix or queue_name)
    if queue.startswith(f"{prefix}-"):
        queue = queue[len(prefix) + 1 :]
    # A queue name ending in ``-machine`` is already an explicit TPU naming
    # prefix. Preserve it so workload owners can use stable region/accelerator
    # names without Jobman's implementation detail appearing in GCP.
    if queue.endswith("-machine") and (
        resource_name_prefix is not None or re.fullmatch(
            r"[a-z]+-[a-z]+[0-9]+-v[0-9]+[a-z]*-[0-9]+-machine", queue
        )
    ):
        name = f"{prefix}-{queue}-{slot + index_start}"
    else:
        name = f"{prefix}-jobman-{queue}-{slot + 1}"
    if not name[0].isalpha():
        name = f"u-{name}"
    return name[:63].rstrip("-")
