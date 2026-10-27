"""Opt-in public checkpoint publication and anonymous, pinned worker downloads.

Only explicit manifest files are transferred. This module performs no transfer
at import time. Call publication on the host holding the local snapshot.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

ENDPOINT = "https://huggingface.co"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(value):
    if (not isinstance(value, str) or not value or
            PurePosixPath(value).is_absolute() or
            any(part in {"", ".", ".."} for part in value.split("/")) or
            "\\" in value or any(ord(c) < 32 for c in value)):
        raise ValueError("artifact paths must be safe relative POSIX paths")
    return value


def validate_reference(ref):
    if set(ref) != {"repo_id", "revision", "manifest", "manifest_sha256"}:
        raise ValueError("checkpoint reference requires repo_id, revision, manifest, manifest_sha256")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", ref["repo_id"]):
        raise ValueError("invalid Hugging Face repository ID")
    if not re.fullmatch(r"[0-9a-f]{40}", ref["revision"]):
        raise ValueError("revision must be an immutable 40-character commit SHA")
    if not re.fullmatch(r"[0-9a-f]{64}", ref["manifest_sha256"]):
        raise ValueError("manifest_sha256 must be a SHA256 digest")
    _relative(ref["manifest"])
    return ref


def validate_latest_selector(selector):
    if set(selector) != {"mode", "repo_id", "experiment_id"} or selector["mode"] != "latest":
        raise ValueError("latest checkpoint requires mode, repo_id, experiment_id")
    validate_reference(dict(repo_id=selector["repo_id"], revision="0" * 40,
                            manifest="latest.json", manifest_sha256="0" * 64))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", selector["experiment_id"]):
        raise ValueError("invalid checkpoint experiment_id")
    return selector


def _latest_payload(repo_id, revision, *, missing_ok=False, filename="latest.json"):
    # Exact object read, not a repository/bucket listing. Revision is pinned by
    # the caller so a concurrent publication cannot mix metadata and artifacts.
    with tempfile.TemporaryDirectory(prefix="jobman-latest-") as temporary:
        path = Path(temporary) / "latest.json"
        try:
            _fetch(dict(repo_id=repo_id, revision=revision), filename, path)
        except HTTPError as exc:
            if missing_ok and exc.code == 404:
                return None
            raise
        return path.read_bytes()


def _resume_manifest(payload, experiment_id):
    manifest = validate_manifest(json.loads(payload))
    if manifest["experiment_id"] != experiment_id or not manifest["resumable"]:
        raise ValueError("latest checkpoint must be full resumable state for this experiment")
    return manifest


def resolve_latest_checkpoint(selector):
    """Fresh HEAD of one public object, then read it at the exact returned SHA.

    Never fall back to an older local cache or model-only checkpoint on errors.
    All workers must receive this returned reference, not resolve independently.
    """
    validate_latest_selector(selector)
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    url = hf_hub_url(selector["repo_id"], "latest.json", revision="main", endpoint=ENDPOINT)
    metadata = get_hf_file_metadata(url, token=False)
    revision = metadata.commit_hash
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("latest checkpoint metadata has no immutable commit SHA")
    payload = _latest_payload(selector["repo_id"], revision)
    manifest = _resume_manifest(payload, selector["experiment_id"])
    return validate_reference(dict(repo_id=selector["repo_id"], revision=revision,
        manifest="checkpoints/" + manifest["checkpoint_id"] + "/manifest.json",
        manifest_sha256=hashlib.sha256(payload).hexdigest()))


def resolve_attempt_checkpoint(selector, receipt_path):
    """Persist one selection for this attempt; new attempts resolve afresh."""
    validate_latest_selector(selector)
    receipt_path = Path(receipt_path)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["selector"] != selector:
                raise ValueError("checkpoint selector differs from attempt receipt")
            return validate_reference(receipt["reference"])
        reference = resolve_latest_checkpoint(selector)
        receipt = dict(selector=selector, reference=reference)
        fd, temporary = tempfile.mkstemp(dir=receipt_path.parent, prefix=".checkpoint-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(_json(receipt))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, receipt_path)
            directory_fd = os.open(receipt_path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return reference


def validate_manifest(manifest):
    if set(manifest) != {"version", "experiment_id", "checkpoint_id", "step", "resumable", "public", "files"}:
        raise ValueError("invalid checkpoint manifest fields")
    if manifest["version"] != 1 or manifest["public"] is not True:
        raise ValueError("manifest must explicitly approve public publication")
    for name in ("experiment_id", "checkpoint_id"):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", manifest[name]):
            raise ValueError("invalid " + name)
    if type(manifest["step"]) is not int or manifest["step"] < 0:
        raise ValueError("step must be a nonnegative integer")
    if type(manifest["resumable"]) is not bool:
        raise ValueError("resumable must be boolean")
    if not isinstance(manifest["files"], list) or not manifest["files"]:
        raise ValueError("manifest needs explicit files")
    paths, roles = set(), set()
    for item in manifest["files"]:
        if set(item) != {"path", "size", "sha256", "role"}:
            raise ValueError("each file needs path, size, sha256, role")
        path = _relative(item["path"])
        if path == "manifest.json" or path.startswith("manifest.json/") or path in paths:
            raise ValueError("duplicate or reserved artifact path")
        if any(path.startswith(p + "/") or p.startswith(path + "/") for p in paths):
            raise ValueError("conflicting artifact paths")
        if any((part.startswith(".") and part not in {".zarray", ".zattrs", ".zgroup", ".metadata"}) or part.lower() in {
            "credentials", "token", "token.json", "id_rsa", "id_ed25519",
            "service-account.json", "service_account.json"} for part in path.split("/")):
            raise ValueError("secret or hidden artifact path is not publishable")
        if type(item["size"]) is not int or item["size"] < 0:
            raise ValueError("invalid artifact size")
        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError("invalid artifact digest")
        if item["role"] not in {"model", "config", "tokenizer", "optimizer", "rng", "data_progress"}:
            raise ValueError("invalid artifact role; private data is not publishable")
        paths.add(path)
        roles.add(item["role"])
    if "model" not in roles:
        raise ValueError("manifest needs model state")
    if manifest["resumable"] and not {"optimizer", "rng", "data_progress"} <= roles:
        raise ValueError("resumable snapshots need optimizer, rng, and data_progress state")
    return manifest


def _checked_path(root, name):
    path = root / _relative(name)
    current = root
    if root.is_symlink():
        raise ValueError("symlink checkpoint root")
    for part in PurePosixPath(name).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink artifact path")
    return path


def _matches(path, item):
    return path.is_file() and path.stat().st_size == item["size"] and _digest(path) == item["sha256"]


def publish_checkpoint(source_root, manifest, *, api=None):
    """Explicitly publish an approved manifest, returning a pinned reference.

    The caller approves public release through manifest.public=true and must
    exclude secrets/private source data, including from data-progress contents.
    This is never called implicitly by submission or scheduling.
    """
    validate_manifest(manifest)
    from huggingface_hub import HfApi, CommitOperationAdd

    api = api or HfApi(endpoint=ENDPOINT)
    owner = api.whoami()["name"]
    repo_id = owner + "/jobman-" + manifest["experiment_id"]
    prefix = "checkpoints/" + manifest["checkpoint_id"]
    payload = _json(manifest)
    source_root = Path(source_root).absolute()
    # Freeze explicit files so concurrent saves cannot invalidate the manifest.
    with tempfile.TemporaryDirectory(prefix="jobman-publish-") as temporary:
        frozen = Path(temporary)
        operations = []
        for item in manifest["files"]:
            source = _checked_path(source_root, item["path"])
            target = frozen / item["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if not _matches(target, item):
                raise ValueError("snapshot changed or failed integrity: " + item["path"])
            operations.append(CommitOperationAdd(path_in_repo=prefix + "/" + item["path"], path_or_fileobj=target))
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        info = api.model_info(repo_id=repo_id)
        if info.private or info.gated:
            raise ValueError("checkpoint repository must be public and ungated; visibility was not changed")
        existing = _latest_payload(repo_id, info.sha, missing_ok=True,
                                   filename=prefix + "/manifest.json")
        if existing is not None and existing != payload:
            raise ValueError("checkpoint_id already belongs to a different snapshot")
        # The latest manifest and all artifacts become visible in one commit.
        # CAS on the observed parent prevents concurrent publishers from silently
        # overwriting newer progress. On conflict the caller must retry/re-read.
        if manifest["resumable"]:
            previous = _latest_payload(repo_id, info.sha, missing_ok=True)
            latest = _resume_manifest(previous, manifest["experiment_id"]) if previous is not None else None
            if latest is not None and manifest["step"] == latest["step"] and payload != previous:
                raise ValueError("ambiguous checkpoints at the same optimizer step")
            if latest is None or manifest["step"] > latest["step"]:
                operations.append(CommitOperationAdd(path_in_repo="latest.json", path_or_fileobj=payload))
        operations.append(CommitOperationAdd(path_in_repo=prefix + "/manifest.json", path_or_fileobj=payload))
        commit = api.create_commit(repo_id=repo_id, repo_type="model", operations=operations,
                                   commit_message="Jobman checkpoint " + manifest["checkpoint_id"],
                                   parent_commit=info.sha)
    return validate_reference(dict(repo_id=repo_id, revision=commit.oid,
                                   manifest=prefix + "/manifest.json",
                                   manifest_sha256=hashlib.sha256(payload).hexdigest()))


def _fetch(ref, name, target):
    url = ENDPOINT + "/" + ref["repo_id"] + "/resolve/" + ref["revision"] + "/" + quote(name, safe="/")
    # Anonymous downloads do not forward uploader credentials to another region.
    with urlopen(url, timeout=120) as response, target.open("wb") as output:
        shutil.copyfileobj(response, output, 8 * 1024 * 1024)


def download_checkpoint(ref, destination, *, fetch=None):
    """Verify exact objects before atomically exposing a worker-local snapshot.

    Partial files survive retries but are never returned as usable checkpoints.
    There is no bucket or repository listing. Integrity is not restore evidence.
    """
    validate_reference(ref)
    fetch = fetch or _fetch
    root = Path(destination).expanduser().absolute()
    root.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(_json(ref)).hexdigest()
    target = _checked_path(root, identity)
    staging = _checked_path(root, identity + ".partial")
    lock_path = _checked_path(root, identity + ".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        active = target if target.exists() else staging
        active.mkdir(exist_ok=True)
        manifest_path = _checked_path(active, "manifest.json")
        if not manifest_path.is_file() or _digest(manifest_path) != ref["manifest_sha256"]:
            if active == target:
                raise ValueError("completed checkpoint manifest is corrupt")
            fetch(ref, ref["manifest"], manifest_path)
        if _digest(manifest_path) != ref["manifest_sha256"]:
            raise ValueError("checkpoint manifest integrity failed")
        manifest = validate_manifest(json.loads(manifest_path.read_text()))
        prefix = str(PurePosixPath(ref["manifest"]).parent)
        for item in manifest["files"]:
            path = _checked_path(active, item["path"])
            if not _matches(path, item):
                if active == target:
                    raise ValueError("completed checkpoint is corrupt: " + item["path"])
                path.parent.mkdir(parents=True, exist_ok=True)
                name = item["path"] if prefix == "." else prefix + "/" + item["path"]
                fetch(ref, name, path)
                if not _matches(path, item):
                    raise ValueError("checkpoint integrity failed: " + item["path"])
        if active != target:
            os.replace(staging, target)
        return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="JSON reference file")
    parser.add_argument("destination", help="worker-local cache root")
    args = parser.parse_args()
    ref = validate_reference(json.loads(Path(args.reference).read_text()))
    print(f"[jobman-checkpoint] staging {ref['repo_id']}@{ref['revision']}", file=sys.stderr, flush=True)
    directory = download_checkpoint(ref, args.destination)
    print("[jobman-checkpoint] integrity checked; ready for workload restore", file=sys.stderr, flush=True)
    print(directory)


if __name__ == "__main__":
    main()
