"""Recognize harmless capacity loops from exact controller-local job snapshots.

This is static validation only. Scripts are never executed or discovered by a
bucket/prefix scan, and arbitrary workload scripts fail closed.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path


def safe_capacity_script(code: bytes) -> bool:
    if not code or len(code) > 16384:
        return False
    try:
        source = code.decode('utf-8').replace('\\\n', ' ')
    except UnicodeDecodeError:
        return False
    if '`' in source or '\\' in source:
        return False
    lines = [line.strip() for line in source.splitlines() if line.strip() and not line.lstrip().startswith('#')]
    if not lines or lines[-1] != 'done' or lines.count('while true; do') != 1 or lines.count('done') != 1:
        return False
    loop = lines.index('while true; do')
    loop_lines = lines[loop + 1:-1]
    if not loop_lines or not any(re.fullmatch(r'sleep [1-9][0-9]*(?:[smhd])?', line) for line in loop_lines):
        return False

    def echo(line):
        if not line.startswith('echo "') or not line.endswith('"'):
            return False
        message = line[6:-1]
        message = message.replace('$(hostname)', 'HOST').replace('$(date -u +%Y-%m-%dT%H:%M:%SZ)', 'TIME')
        message = re.sub(r'\$[A-Za-z_][A-Za-z0-9_]*', 'VALUE', message)
        return not any(character in message for character in ('"', '\\', '`', '$'))

    if any(not (echo(line) or re.fullmatch(r'sleep [1-9][0-9]*(?:[smhd])?', line)) for line in loop_lines):
        return False
    operand = r'(?:"\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[A-Za-z_][A-Za-z0-9_]*(?::\?|\^\^)?\})"|[0-9]+|/home/[A-Za-z0-9_/-]+)'
    cases = 0
    for line in lines[:loop]:
        if line == 'set -Eeuo pipefail' or echo(line):
            continue
        if re.fullmatch(r': "\$\{[A-Z_][A-Z0-9_]*:\?\}"', line):
            continue
        if re.fullmatch('test ' + operand + r' (?:=|-ge|-le) ' + operand, line):
            continue
        if re.fullmatch(r'mountpoint -q "\$[A-Z_][A-Z0-9_]*"', line):
            continue
        if re.fullmatch(r'test "\$\(findmnt -no SOURCE "\$[A-Z_][A-Z0-9_]*"\)" = "\$[A-Z_][A-Z0-9_]*"', line):
            continue
        if re.fullmatch(r"[a-z_]+=\$\(gcloud storage buckets describe \"gs://\$[A-Z_][A-Z0-9_]*\"\s+--format='value\(location\)'\)", line):
            continue
        if re.fullmatch(r'[a-z_]+=\$\{[A-Z_][A-Z0-9_]*##\*-\}', line):
            continue
        if re.fullmatch(r'case "\$\{[A-Z_][A-Z0-9_]*:\?\}" in', line) and cases == 0:
            cases = 1
            continue
        if cases and re.fullmatch(r'"\$[A-Z_][A-Z0-9_]*"-\*(?:\|[A-Za-z0-9._-]+\*)?\) ;;', line):
            continue
        if cases and line.startswith('*) ') and line.endswith(' >&2; exit 2 ;;') and echo(line[3:-len(' >&2; exit 2 ;;')]):
            continue
        if line == 'esac' and cases == 1:
            cases = 0
            continue
        return False
    return cases == 0


def _local_snapshot_filesystem(path: Path) -> bool:
    """Use kernel mount metadata before reading a snapshot, never mount scans."""
    try:
        mount = None
        for line in Path('/proc/self/mountinfo').read_text().splitlines():
            fields = line.split()
            separator = fields.index('-')
            point = fields[4].replace('\\040', ' ').replace('\\011', '\t').replace('\\134', '\\')
            prefix = point.rstrip('/') + '/'
            if str(path) == point or str(path).startswith(prefix):
                if mount is None or len(point) > len(mount[0]):
                    mount = point, fields[separator + 1]
        return mount is not None and mount[1] in {'ext4', 'xfs', 'btrfs', 'overlay', 'tmpfs'}
    except (OSError, ValueError, IndexError):
        return False


def capacity_script_sha256(database, resource: dict) -> str | None:
    job_id = resource.get('job_id')
    if not isinstance(job_id, str) or not re.fullmatch(r'[A-Za-z0-9._-]+', job_id):
        return None
    # Explicit workload/finalizer associations always take precedence over a
    # hold-like script or task name; they are not reassignment candidates.
    links = [row for row in database.experiment_jobs() if row['job_id'] == job_id]
    if any(row['role'] != 'CAPACITY_REQUEST' for row in links):
        return None
    jobs = database.jobs(job_id=job_id)
    if len(jobs) != 1 or jobs[0]['current_resource'] != resource['resource_id']:
        return None
    expected = Path(database.root) / 'jobs' / job_id / 'input'
    if Path(jobs[0]['snapshot_dir']) != expected:
        return None
    source = expected / 'run.sh'
    if not _local_snapshot_filesystem(source):
        return None
    try:
        # Never follow a supplied snapshot symlink into mounted object storage.
        if any(path.is_symlink() for path in (source, expected, expected.parent, expected.parent.parent)):
            return None
        with source.open('rb') as handle:
            code = handle.read(16385)
        return hashlib.sha256(code).hexdigest() if safe_capacity_script(code) else None
    except OSError:
        return None
