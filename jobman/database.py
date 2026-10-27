from __future__ import annotations

import json
import math
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from jobman.naming import tpu_resource_name, with_user_prefix


TERMINAL_STATES = {"SUCCEEDED", "FAILED", "BLOCKED", "CANCELLED"}
ACTIVE_STATES = {"PROVISIONING", "PREPARING", "RUNNING"}
REQUEUEABLE_STATES = {"FAILED", "BLOCKED", "CANCELLED"}


def state_root() -> Path:
    override = os.environ.get("JOBMAN_STATE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    xdg = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "state"
    return (base / "jobman").resolve()


class Database:
    def __init__(self, root: Path | None = None):
        self.root = (root or state_root()).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.root, 0o700)
        self.jobs_root = self.root / "jobs"
        self.jobs_root.mkdir(exist_ok=True, mode=0o700)
        os.chmod(self.jobs_root, 0o700)
        self.path = self.root / "jobman.db"
        self._initialize()
        os.chmod(self.path, 0o600)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def transaction(self):
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS queues (
                    name TEXT PRIMARY KEY,
                    config_path TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'STOPPED',
                    supervisor_pid INTEGER,
                    error TEXT,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS resources (
                    id TEXT PRIMARY KEY,
                    queue_name TEXT NOT NULL REFERENCES queues(name),
                    slot INTEGER NOT NULL,
                    generation INTEGER NOT NULL DEFAULT 0,
                    tpu_name TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ABSENT',
                    idle_since REAL,
                    error TEXT,
                    updated_at REAL,
                    UNIQUE(queue_name, slot)
                );

                CREATE TABLE IF NOT EXISTS resource_observations (
                    resource_id TEXT PRIMARY KEY REFERENCES resources(id) ON DELETE CASCADE,
                    vm_state TEXT NOT NULL,
                    queued_resource_state TEXT NOT NULL,
                    observed_at REAL NOT NULL,
                    error TEXT
                );

                CREATE TABLE IF NOT EXISTS experiment_states (
                    experiment_id TEXT PRIMARY KEY,
                    lifecycle TEXT NOT NULL DEFAULT 'ACTIVE',
                    completed_at REAL,
                    note TEXT,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiment_jobs (
                    experiment_id TEXT NOT NULL,
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    attached_at REAL NOT NULL,
                    detached_at REAL,
                    PRIMARY KEY(experiment_id, job_id)
                );

                CREATE TABLE IF NOT EXISTS workload_heartbeats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    job_id TEXT REFERENCES jobs(id) ON DELETE SET NULL,
                    observed_at REAL NOT NULL,
                    phase TEXT NOT NULL,
                    completed_units INTEGER,
                    total_units INTEGER,
                    detail TEXT
                );

                CREATE TABLE IF NOT EXISTS experiment_shards (
                    experiment_id TEXT NOT NULL REFERENCES experiment_states(experiment_id)
                      ON DELETE CASCADE,
                    shard_id TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    current_attempt_id INTEGER,
                    current_claim_token TEXT,
                    completed_attempt_id INTEGER,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY(experiment_id, shard_id)
                );

                CREATE TABLE IF NOT EXISTS shard_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    shard_id TEXT NOT NULL,
                    claim_token TEXT NOT NULL UNIQUE,
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    job_attempt_number INTEGER NOT NULL,
                    resource_id TEXT REFERENCES resources(id),
                    queue_name TEXT REFERENCES queues(name),
                    tpu_name TEXT,
                    zone TEXT,
                    region TEXT,
                    spot INTEGER,
                    claimed_at REAL NOT NULL,
                    lease_expires_at REAL NOT NULL,
                    ended_at REAL,
                    outcome TEXT NOT NULL DEFAULT 'CLAIMED',
                    output_uri TEXT,
                    output_checksum TEXT,
                    detail TEXT,
                    FOREIGN KEY(experiment_id, shard_id)
                      REFERENCES experiment_shards(experiment_id, shard_id)
                      ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    submission_group TEXT NOT NULL,
                    submission_id TEXT NOT NULL,
                    task_name TEXT NOT NULL,
                    queue_name TEXT NOT NULL REFERENCES queues(name),
                    submission_order INTEGER NOT NULL,
                    task_json TEXT NOT NULL,
                    snapshot_dir TEXT NOT NULL,
                    status TEXT NOT NULL,
                    submitted_at REAL NOT NULL,
                    first_dispatched_at REAL,
                    retry_deadline REAL,
                    next_attempt_at REAL,
                    current_resource TEXT REFERENCES resources(id),
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    archived_at REAL,
                    UNIQUE(submission_group, submission_id)
                );

                CREATE TABLE IF NOT EXISTS job_queues (
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    queue_name TEXT NOT NULL REFERENCES queues(name),
                    PRIMARY KEY(job_id, queue_name)
                );

                CREATE TABLE IF NOT EXISTS capacity_requests (
                    resource_id TEXT PRIMARY KEY REFERENCES resources(id) ON DELETE CASCADE,
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    queue_name TEXT NOT NULL REFERENCES queues(name),
                    requested_at REAL NOT NULL,
                    UNIQUE(job_id, queue_name)
                );

                CREATE TABLE IF NOT EXISTS dependencies (
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    depends_on_job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    PRIMARY KEY(job_id, depends_on_job_id)
                );

                CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    number INTEGER NOT NULL,
                    resource_id TEXT REFERENCES resources(id),
                    status TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    outcome TEXT,
                    detail TEXT,
                    worker_results_json TEXT,
                    log_dir TEXT NOT NULL,
                    controller_status TEXT,
                    controller_pid INTEGER,
                    controller_restarts INTEGER NOT NULL DEFAULT 0,
                    controller_exit_code INTEGER,
                    controller_error TEXT,
                    controller_updated_at REAL,
                    UNIQUE(job_id, number)
                );

                CREATE INDEX IF NOT EXISTS jobs_queue_status_idx
                    ON jobs(queue_name, status, submitted_at);
                CREATE INDEX IF NOT EXISTS job_queues_queue_idx
                    ON job_queues(queue_name, job_id);
                CREATE INDEX IF NOT EXISTS capacity_requests_job_idx
                    ON capacity_requests(job_id, queue_name);
                CREATE INDEX IF NOT EXISTS attempts_job_idx ON attempts(job_id, number);
                CREATE INDEX IF NOT EXISTS experiment_jobs_active_idx
                    ON experiment_jobs(experiment_id, detached_at, attached_at);
                CREATE INDEX IF NOT EXISTS workload_heartbeats_latest_idx
                    ON workload_heartbeats(experiment_id, observed_at DESC, id DESC);
                CREATE INDEX IF NOT EXISTS experiment_shards_status_idx
                    ON experiment_shards(experiment_id, status, shard_id);
                CREATE INDEX IF NOT EXISTS shard_attempts_shard_idx
                    ON shard_attempts(experiment_id, shard_id, id);
                """
            )
            from jobman.external import initialize as initialize_external
            initialize_external(connection)
            # Existing v4 jobs predate multi-queue dispatch. Their original
            # queue remains their sole eligible queue after an in-place upgrade.
            connection.execute(
                """
                INSERT OR IGNORE INTO job_queues(job_id, queue_name)
                SELECT id, queue_name FROM jobs
                """
            )
            resource_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(resources)")
            }
            if "updated_at" not in resource_columns:
                connection.execute("ALTER TABLE resources ADD COLUMN updated_at REAL")
            # Multiple controllers may upgrade concurrently on startup.
            connection.execute('BEGIN IMMEDIATE')
            try:
                observation_columns = {row["name"] for row in connection.execute(
                    "PRAGMA table_info(resource_observations)")}
                if "identity_json" not in observation_columns:
                    connection.execute("ALTER TABLE resource_observations ADD COLUMN identity_json TEXT")
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(jobs)")}
            if "submission_order" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN submission_order INTEGER NOT NULL DEFAULT 0")
            if "archived_at" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN archived_at REAL")
            attempt_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(attempts)")
            }
            attempt_migrations = {
                "controller_status": "TEXT",
                "controller_pid": "INTEGER",
                "controller_restarts": "INTEGER NOT NULL DEFAULT 0",
                "controller_exit_code": "INTEGER",
                "controller_error": "TEXT",
                "controller_updated_at": "REAL",
            }
            for name, declaration in attempt_migrations.items():
                if name not in attempt_columns:
                    connection.execute(
                        f"ALTER TABLE attempts ADD COLUMN {name} {declaration}"
                    )

    def register_queue(self, *, name: str, config_path: str, config_json: str, config_hash: str) -> None:
        now = time.time()
        with self.transaction() as connection:
            existing = connection.execute("SELECT * FROM queues WHERE name = ?", (name,)).fetchone()
            if existing and existing["config_hash"] != config_hash and existing["status"] == "RUNNING":
                raise ValueError(f"queue {name!r} is already running with a different configuration")
            connection.execute(
                """
                INSERT INTO queues(name, config_path, config_json, config_hash, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                  config_path=excluded.config_path,
                  config_json=excluded.config_json,
                  config_hash=excluded.config_hash,
                  updated_at=excluded.updated_at
                """,
                (name, config_path, config_json, config_hash, now),
            )

    def ensure_resources(
        self,
        queue_name: str,
        capacity: int,
        *,
        user: str,
        resource_index_start: int = 1,
        resource_name_prefix: str | None = None,
    ) -> None:
        now = time.time()
        with self.transaction() as connection:
            for slot in range(capacity):
                resource_id = f"{queue_name}:{slot}"
                safe_name = tpu_resource_name(
                    user,
                    queue_name,
                    slot,
                    index_start=resource_index_start,
                    resource_name_prefix=resource_name_prefix,
                )
                connection.execute(
                    """
                    INSERT INTO resources(id, queue_name, slot, tpu_name, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                      tpu_name=excluded.tpu_name
                    WHERE resources.status='ABSENT' AND resources.generation=0
                    """,
                    (resource_id, queue_name, slot, safe_name, now),
                )

    def prune_resources(self, queue_name: str, capacity: int) -> None:
        with self.transaction() as connection:
            extras = connection.execute(
                "SELECT * FROM resources WHERE queue_name=? AND slot>=?", (queue_name, capacity)
            ).fetchall()
            active = [row["tpu_name"] for row in extras if row["status"] != "ABSENT"]
            if active:
                raise ValueError(f"cannot reduce queue capacity while resources exist: {active}")
            connection.execute(
                "DELETE FROM resources WHERE queue_name=? AND slot>=?", (queue_name, capacity)
            )

    def create_submission(
        self,
        queue_name: str,
        entries: list[dict],
        *,
        user: str,
        eligible_queue_names: list[str] | None = None,
    ) -> list[str]:
        eligible_queue_names = list(dict.fromkeys(eligible_queue_names or [queue_name]))
        if queue_name not in eligible_queue_names:
            eligible_queue_names.insert(0, queue_name)
        group = with_user_prefix(user, f"s-{uuid.uuid4().hex[:12]}")
        now = time.time()
        ids_by_alias = {
            entry["submission_id"]: with_user_prefix(
                user, entry.get("job_id", f"j-{uuid.uuid4().hex[:12]}")
            )
            for entry in entries
        }
        with self.transaction() as connection:
            known_queues = {
                row["name"]
                for row in connection.execute(
                    f"SELECT name FROM queues WHERE name IN ({','.join('?' for _ in eligible_queue_names)})",
                    eligible_queue_names,
                ).fetchall()
            }
            missing_queues = [name for name in eligible_queue_names if name not in known_queues]
            if missing_queues:
                raise ValueError(f"queue not found: {', '.join(missing_queues)}")
            for position, entry in enumerate(entries):
                job_id = ids_by_alias[entry["submission_id"]]
                status = "WAITING" if entry["needs"] else "QUEUED"
                connection.execute(
                    """
                    INSERT INTO jobs(
                      id, submission_group, submission_id, task_name, queue_name, submission_order,
                      task_json, snapshot_dir, status, submitted_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        group,
                        entry["submission_id"],
                        with_user_prefix(user, entry["task_name"]),
                        queue_name,
                        position,
                        entry["task_json"],
                        entry["snapshot_dir"],
                        status,
                        now,
                    ),
                )
                connection.executemany(
                    "INSERT INTO job_queues(job_id, queue_name) VALUES (?, ?)",
                    [(job_id, eligible) for eligible in eligible_queue_names],
                )
            for entry in entries:
                job_id = ids_by_alias[entry["submission_id"]]
                for dependency in entry["needs"]:
                    connection.execute(
                        "INSERT INTO dependencies(job_id, depends_on_job_id) VALUES (?, ?)",
                        (job_id, ids_by_alias[dependency]),
                    )
        return [ids_by_alias[entry["submission_id"]] for entry in entries]

    def update_dependency_states(self, queue_name: str) -> None:
        with self.transaction() as connection:
            waiting = connection.execute(
                """
                SELECT job.id FROM jobs AS job
                JOIN job_queues AS eligible ON eligible.job_id=job.id
                WHERE eligible.queue_name=? AND job.status='WAITING'
                """,
                (queue_name,),
            ).fetchall()
            for row in waiting:
                states = [
                    result["status"]
                    for result in connection.execute(
                        """
                        SELECT parent.status FROM dependencies dep
                        JOIN jobs parent ON parent.id = dep.depends_on_job_id
                        WHERE dep.job_id = ?
                        """,
                        (row["id"],),
                    ).fetchall()
                ]
                if any(state in {"FAILED", "BLOCKED", "CANCELLED"} for state in states):
                    connection.execute(
                        "UPDATE jobs SET status='BLOCKED', last_error='dependency did not succeed' WHERE id=?",
                        (row["id"],),
                    )
                elif states and all(state == "SUCCEEDED" for state in states):
                    connection.execute("UPDATE jobs SET status='QUEUED' WHERE id=?", (row["id"],))

    def expire_retries(self, queue_name: str, now: float | None = None) -> None:
        now = now or time.time()
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET status='FAILED', last_error=COALESCE(last_error, 'retry deadline expired')
                WHERE status IN ('QUEUED', 'RETRY_WAIT')
                  AND retry_deadline IS NOT NULL AND retry_deadline <= ? AND EXISTS (
                  SELECT 1 FROM job_queues AS eligible
                  WHERE eligible.job_id=jobs.id AND eligible.queue_name=?
                )
                """,
                (now, queue_name),
            )

    def has_dispatchable_job(self, queue_name: str, now: float | None = None) -> bool:
        now = now or time.time()
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT 1 FROM jobs
                WHERE EXISTS (
                  SELECT 1 FROM job_queues AS eligible
                  WHERE eligible.job_id=jobs.id AND eligible.queue_name=?
                ) AND (
                  status='QUEUED' OR
                  (status='RETRY_WAIT' AND next_attempt_at <= ? AND retry_deadline > ?)
                ) LIMIT 1
                """,
                (queue_name, now, now),
            ).fetchone() is not None

    def reserve_job(self, queue_name: str, resource_id: str, retry_seconds: Callable[[str], int]) -> sqlite3.Row | None:
        now = time.time()
        with self.transaction() as connection:
            resource = connection.execute(
                "SELECT queue_name FROM resources WHERE id=?", (resource_id,)
            ).fetchone()
            if resource is None:
                raise ValueError(f"resource not found: {resource_id}")
            if resource["queue_name"] != queue_name:
                raise ValueError(
                    f"resource {resource_id} belongs to queue {resource['queue_name']}, not {queue_name}"
                )
            row = connection.execute(
                """
                SELECT job.* FROM jobs AS job
                JOIN job_queues AS eligible ON eligible.job_id=job.id
                WHERE eligible.queue_name=? AND (
                  job.status='QUEUED' OR
                  (job.status='RETRY_WAIT' AND job.next_attempt_at <= ? AND job.retry_deadline > ?)
                ) ORDER BY job.submitted_at, job.submission_order, job.id LIMIT 1
                """,
                (queue_name, now, now),
            ).fetchone()
            if row is None:
                return None
            first = row["first_dispatched_at"] or now
            deadline = row["retry_deadline"]
            if deadline is None:
                deadline = first + retry_seconds(json.loads(row["task_json"])["retry_for"])
            connection.execute(
                """
                UPDATE jobs SET status='PROVISIONING', first_dispatched_at=?, retry_deadline=?,
                  current_resource=?, last_error=NULL WHERE id=?
                """,
                (first, deadline, resource_id, row["id"]),
            )
            # A prepared slot won the job. Cancel every speculative capacity
            # request for it so losing queues can stop waiting for this work.
            connection.execute(
                "DELETE FROM capacity_requests WHERE job_id=?", (row["id"],)
            )
            return connection.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()

    def request_capacity(
        self,
        queue_name: str,
        resource_id: str,
        retry_seconds: Callable[[str], int],
    ) -> sqlite3.Row | None:
        """Non-exclusively associate an absent slot with queued pool work.

        At most one slot per queue requests capacity for a given job, while a
        different eligible queue may request capacity for the same job. The
        first prepared slot still has to win ``reserve_job`` atomically.
        """
        now = time.time()
        with self.transaction() as connection:
            resource = connection.execute(
                "SELECT queue_name FROM resources WHERE id=?", (resource_id,)
            ).fetchone()
            if resource is None:
                raise ValueError(f"resource not found: {resource_id}")
            if resource["queue_name"] != queue_name:
                raise ValueError(
                    f"resource {resource_id} belongs to queue {resource['queue_name']}, not {queue_name}"
                )

            existing = connection.execute(
                """
                SELECT job.* FROM capacity_requests AS request
                JOIN jobs AS job ON job.id=request.job_id
                WHERE request.resource_id=? AND (
                  job.status='QUEUED' OR
                  (job.status='RETRY_WAIT' AND job.next_attempt_at <= ? AND job.retry_deadline > ?)
                )
                """,
                (resource_id, now, now),
            ).fetchone()
            if existing is not None:
                return existing
            connection.execute(
                "DELETE FROM capacity_requests WHERE resource_id=?", (resource_id,)
            )

            row = connection.execute(
                """
                SELECT job.* FROM jobs AS job
                JOIN job_queues AS eligible ON eligible.job_id=job.id
                WHERE eligible.queue_name=? AND (
                  (job.status='QUEUED' AND (
                    job.retry_deadline IS NULL OR job.retry_deadline > ?
                  )) OR
                  (job.status='RETRY_WAIT' AND job.next_attempt_at <= ? AND job.retry_deadline > ?)
                ) AND NOT EXISTS (
                  SELECT 1 FROM capacity_requests AS request
                  WHERE request.job_id=job.id AND request.queue_name=?
                )
                ORDER BY job.submitted_at, job.submission_order, job.id LIMIT 1
                """,
                (queue_name, now, now, now, queue_name),
            ).fetchone()
            if row is None:
                return None
            first = row["first_dispatched_at"] or now
            deadline = row["retry_deadline"]
            if deadline is None:
                deadline = first + retry_seconds(json.loads(row["task_json"])["retry_for"])
            connection.execute(
                """
                UPDATE jobs SET first_dispatched_at=?, retry_deadline=?
                WHERE id=?
                """,
                (first, deadline, row["id"]),
            )
            connection.execute(
                """
                INSERT INTO capacity_requests(resource_id, job_id, queue_name, requested_at)
                VALUES (?, ?, ?, ?)
                """,
                (resource_id, row["id"], queue_name, now),
            )
            return connection.execute(
                "SELECT * FROM jobs WHERE id=?", (row["id"],)
            ).fetchone()

    def release_capacity_request(self, resource_id: str) -> None:
        with self.transaction() as connection:
            connection.execute(
                "DELETE FROM capacity_requests WHERE resource_id=?", (resource_id,)
            )

    def capacity_request_is_active(self, resource_id: str) -> bool:
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT 1 FROM capacity_requests AS request
                JOIN jobs AS job ON job.id=request.job_id
                WHERE request.resource_id=? AND job.status IN ('QUEUED', 'RETRY_WAIT')
                """,
                (resource_id,),
            ).fetchone() is not None

    def clear_capacity_requests(self, queue_name: str) -> None:
        with self.transaction() as connection:
            connection.execute(
                "DELETE FROM capacity_requests WHERE queue_name=?", (queue_name,)
            )

    def start_attempt(self, job_id: str, resource_id: str) -> sqlite3.Row:
        now = time.time()
        with self.transaction() as connection:
            job = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not job or job["status"] not in {"PROVISIONING", "PREPARING"}:
                raise ValueError(f"job {job_id} is not reserved")
            number = job["attempt_count"] + 1
            log_dir = str(self.jobs_root / job_id / "attempts" / f"{number:04d}")
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            task = json.loads(job["task_json"])
            controller_status = "PENDING" if task.get("controller") else None
            connection.execute(
                """
                INSERT INTO attempts(
                  job_id, number, resource_id, status, started_at, log_dir,
                  controller_status, controller_updated_at
                ) VALUES (?, ?, ?, 'RUNNING', ?, ?, ?, ?)
                """,
                (
                    job_id,
                    number,
                    resource_id,
                    now,
                    log_dir,
                    controller_status,
                    now if controller_status else None,
                ),
            )
            connection.execute(
                "UPDATE jobs SET status='RUNNING', attempt_count=? WHERE id=?", (number, job_id)
            )
            return connection.execute(
                "SELECT * FROM attempts WHERE job_id=? AND number=?", (job_id, number)
            ).fetchone()

    def mark_job_preparing(self, job_id: str) -> None:
        """Record that cloud capacity is ready and worker preparation has begun."""
        with self.transaction() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status='PREPARING' WHERE id=? AND status='PROVISIONING'",
                (job_id,),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"job {job_id} is not provisioning")

    def update_controller(
        self,
        job_id: str,
        attempt_number: int,
        *,
        status: str,
        pid: int | None,
        restarts: int,
        exit_code: int | None = None,
        error: str | None = None,
    ) -> None:
        """Persist the latest state of a controller-host workload."""
        with self.transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE attempts SET
                  controller_status=?, controller_pid=?, controller_restarts=?,
                  controller_exit_code=?, controller_error=?, controller_updated_at=?
                WHERE job_id=? AND number=?
                """,
                (
                    status,
                    pid,
                    restarts,
                    exit_code,
                    error,
                    time.time(),
                    job_id,
                    attempt_number,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(
                    f"attempt {attempt_number} not found for controller workload {job_id}"
                )

    def finish_attempt(
        self,
        job_id: str,
        *,
        outcome: str,
        detail: str,
        worker_results: dict,
        backoff_seconds: float,
    ) -> str:
        now = time.time()
        with self.transaction() as connection:
            job = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            attempt = connection.execute(
                "SELECT * FROM attempts WHERE job_id=? ORDER BY number DESC LIMIT 1", (job_id,)
            ).fetchone()
            if not job or not attempt:
                raise ValueError(f"job or attempt not found: {job_id}")
            if outcome == "SUCCEEDED":
                status = "SUCCEEDED"
                next_attempt = None
            elif outcome in {"TASK_FAILED", "PREEMPTED", "INFRA_ERROR"} and now < job["retry_deadline"]:
                status = "RETRY_WAIT"
                next_attempt = min(now + backoff_seconds, job["retry_deadline"])
            else:
                status = "FAILED"
                next_attempt = None
            connection.execute(
                """
                UPDATE attempts SET status='FINISHED', ended_at=?, outcome=?, detail=?, worker_results_json=?
                WHERE id=?
                """,
                (now, outcome, detail, json.dumps(worker_results, sort_keys=True), attempt["id"]),
            )
            self._release_shard_claims_for_job_attempt_in_transaction(
                connection,
                job_id=job_id,
                job_attempt_number=attempt["number"],
                now=now,
                detail=f"Jobman attempt ended with {outcome}",
            )
            connection.execute(
                """
                UPDATE jobs SET status=?, next_attempt_at=?, current_resource=NULL, last_error=? WHERE id=?
                """,
                (status, next_attempt, None if status == "SUCCEEDED" else detail, job_id),
            )
            return status

    def fail_reserved_job(self, job_id: str, detail: str) -> None:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET status='FAILED', current_resource=NULL, last_error=? WHERE id=?",
                (detail, job_id),
            )

    def requeue_reserved_job(self, job_id: str, detail: str, backoff_seconds: float) -> str:
        now = time.time()
        with self.transaction() as connection:
            job = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not job:
                raise ValueError(f"job not found: {job_id}")
            if job["retry_deadline"] is not None and now < job["retry_deadline"]:
                status = "RETRY_WAIT"
                next_attempt = min(now + backoff_seconds, job["retry_deadline"])
            else:
                status = "FAILED"
                next_attempt = None
            connection.execute(
                """
                UPDATE jobs SET status=?, next_attempt_at=?, current_resource=NULL, last_error=? WHERE id=?
                """,
                (status, next_attempt, detail, job_id),
            )
            return status

    def recover_active_jobs(self, queue_name: str) -> list[sqlite3.Row]:
        now = time.time()
        recovered: list[sqlite3.Row] = []
        with self.transaction() as connection:
            rows = connection.execute(
                """
                SELECT job.* FROM jobs AS job
                JOIN resources AS resource ON resource.id=job.current_resource
                WHERE resource.queue_name=?
                  AND job.status IN ('PROVISIONING','PREPARING','RUNNING')
                """,
                (queue_name,),
            ).fetchall()
            for job in rows:
                recovered.append(job)
                deadline = job["retry_deadline"] or now
                status = "RETRY_WAIT" if now < deadline else "FAILED"
                next_attempt = min(now + 30, deadline) if status == "RETRY_WAIT" else None
                connection.execute(
                    """
                    UPDATE jobs SET status=?, next_attempt_at=?, current_resource=NULL,
                      last_error='supervisor restarted during an indeterminate attempt' WHERE id=?
                    """,
                    (status, next_attempt, job["id"]),
                )
                connection.execute(
                    """
                    UPDATE attempts SET status='FINISHED', ended_at=?, outcome='INFRA_ERROR',
                      detail='supervisor restarted during an indeterminate attempt',
                      controller_status=CASE
                        WHEN controller_status IS NULL THEN NULL ELSE 'INTERRUPTED' END,
                      controller_pid=NULL,
                      controller_error=CASE
                        WHEN controller_status IS NULL THEN controller_error
                        ELSE 'supervisor restarted during controller workload' END,
                      controller_updated_at=?
                    WHERE job_id=? AND status='RUNNING'
                    """,
                    (now, now, job["id"]),
                )
                running_attempts = connection.execute(
                    """
                    SELECT number FROM attempts
                    WHERE job_id=? AND status='FINISHED' AND outcome='INFRA_ERROR'
                      AND ended_at=?
                    """,
                    (job["id"], now),
                ).fetchall()
                for attempt in running_attempts:
                    self._release_shard_claims_for_job_attempt_in_transaction(
                        connection,
                        job_id=job["id"],
                        job_attempt_number=attempt["number"],
                        now=now,
                        detail="Jobman supervisor restarted during the attempt",
                    )
        return recovered

    def recover_active_resource(self, resource_id: str, detail: str) -> list[sqlite3.Row]:
        """Release active jobs from one externally verified missing resource.

        This is the slot-scoped counterpart to ``recover_active_jobs``.  It is
        intentionally database-only; callers must prove the cloud resource is
        gone and that the queue supervisor is not running before invoking it.
        """
        now = time.time()
        recovered: list[sqlite3.Row] = []
        with self.transaction() as connection:
            resource = connection.execute(
                "SELECT id FROM resources WHERE id=?", (resource_id,)
            ).fetchone()
            if resource is None:
                raise ValueError(f"resource not found: {resource_id}")
            jobs = connection.execute(
                """
                SELECT * FROM jobs
                WHERE current_resource=?
                  AND status IN ('PROVISIONING','PREPARING','RUNNING')
                """,
                (resource_id,),
            ).fetchall()
            for job in jobs:
                recovered.append(job)
                deadline = job["retry_deadline"] or now
                status = "RETRY_WAIT" if now < deadline else "FAILED"
                next_attempt = min(now + 30, deadline) if status == "RETRY_WAIT" else None
                connection.execute(
                    """
                    UPDATE jobs SET status=?, next_attempt_at=?, current_resource=NULL,
                      last_error=? WHERE id=?
                    """,
                    (status, next_attempt, detail, job["id"]),
                )
                attempts = connection.execute(
                    "SELECT number FROM attempts WHERE job_id=? AND status='RUNNING'",
                    (job["id"],),
                ).fetchall()
                connection.execute(
                    """
                    UPDATE attempts SET status='FINISHED', ended_at=?, outcome='INFRA_ERROR',
                      detail=?, controller_status=CASE
                        WHEN controller_status IS NULL THEN NULL ELSE 'INTERRUPTED' END,
                      controller_pid=NULL, controller_error=CASE
                        WHEN controller_status IS NULL THEN controller_error ELSE ? END,
                      controller_updated_at=?
                    WHERE job_id=? AND status='RUNNING'
                    """,
                    (now, detail, detail, now, job["id"]),
                )
                for attempt in attempts:
                    self._release_shard_claims_for_job_attempt_in_transaction(
                        connection,
                        job_id=job["id"],
                        job_attempt_number=attempt["number"],
                        now=now,
                        detail=detail,
                    )
            connection.execute(
                "DELETE FROM capacity_requests WHERE resource_id=?", (resource_id,)
            )
            connection.execute(
                """
                UPDATE resources SET status='ABSENT', idle_since=NULL, error=NULL,
                  updated_at=? WHERE id=?
                """,
                (now, resource_id),
            )
        return recovered

    def handoff_capacity_identity(self, resource_id: str, old_name: str,
                                  new_name: str, expected_generation: int) -> int:
        """CAS an unowned capacity slot after caller verifies replacement readiness.

        Cloud evidence and preservation-supervisor fencing belong to the caller.
        Both external and native claims are checked in the same transaction as
        the identity update. Old observation generations become invalid.
        """
        if old_name == new_name:
            raise ValueError("Replacement must have a distinct identity")
        with self.transaction() as c:
            row = c.execute("SELECT * FROM resources WHERE id=?", (resource_id,)).fetchone()
            if row is None or row['tpu_name'] != old_name or row['generation'] != expected_generation:
                raise ValueError("Capacity identity changed before handoff")
            if c.execute("SELECT 1 FROM external_runs WHERE resource_id=? AND state IN ('LAUNCHING','RUNNING','UNKNOWN')", (resource_id,)).fetchone():
                raise ValueError("External owner blocks capacity handoff")
            if c.execute("SELECT 1 FROM jobs WHERE current_resource=? AND status IN ('RUNNING','PREPARING','PROVISIONING')", (resource_id,)).fetchone():
                raise ValueError("Native owner blocks capacity handoff")
            if c.execute("SELECT 1 FROM resources WHERE tpu_name=?", (new_name,)).fetchone():
                raise ValueError("Replacement already belongs to a resource slot")
            generation = expected_generation + 1
            c.execute("UPDATE resources SET tpu_name=?,generation=?,status='PROVISIONING',idle_since=NULL,error=NULL,updated_at=? WHERE id=?",
                      (new_name, generation, time.time(), resource_id))
            return generation

    def replace_absent_resource_identity(self, resource_id: str, tpu_name: str) -> int:
        """Advance one proven-absent slot to a new immutable cloud identity."""
        now = time.time()
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT status, generation FROM resources WHERE id=?", (resource_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"resource not found: {resource_id}")
            if row["status"] != "ABSENT":
                raise ValueError(f"resource {resource_id} is not ABSENT")
            owner = connection.execute(
                """SELECT run_id FROM external_runs WHERE resource_id=?
                   AND state IN ('LAUNCHING','RUNNING','UNKNOWN') LIMIT 1""",
                (resource_id,),
            ).fetchone()
            if owner is not None:
                raise ValueError(
                    f"resource {resource_id} has active external run {owner['run_id']}"
                )
            generation = row["generation"] + 1
            connection.execute(
                """UPDATE resources SET tpu_name=?, generation=?, status='ABSENT',
                   idle_since=NULL, error=NULL, updated_at=? WHERE id=?""",
                (tpu_name, generation, now, resource_id),
            )
            return generation

    def release_unused_discovery_registration(self, resource_id: str, expected_name: str) -> None:
        """Remove only stopped, unused discovery bookkeeping; never touch cloud resources.

        The caller must establish canonical replacement ownership and hold the
        board assignment lock. Any workload history prevents removal.
        """
        with self.transaction() as c:
            row = c.execute("SELECT r.*,q.status AS queue_status FROM resources r JOIN queues q ON q.name=r.queue_name WHERE r.id=?", (resource_id,)).fetchone()
            if row is None or row['tpu_name'] != expected_name:
                raise ValueError("Discovery identity changed")
            if not row['queue_name'].startswith(('rebecca-discovered-', 'eval-existing-')) or row['queue_status'] != 'STOPPED':
                raise ValueError("Not stopped discovery bookkeeping")
            for table, column in [('external_runs', 'resource_id'), ('jobs', 'current_resource'), ('attempts', 'resource_id')]:
                if c.execute(f"SELECT 1 FROM {table} WHERE {column}=? LIMIT 1", (resource_id,)).fetchone():
                    raise ValueError("Workload history prevents discovery release")
            if c.execute("SELECT 1 FROM capacity_requests WHERE resource_id=?", (resource_id,)).fetchone():
                raise ValueError("Capacity request prevents discovery release")
            c.execute("DELETE FROM resources WHERE id=?", (resource_id,))

    def resource(self, resource_id: str) -> sqlite3.Row:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM resources WHERE id=?", (resource_id,)).fetchone()
            if row is None:
                raise ValueError(f"resource not found: {resource_id}")
            return row

    def resources(self, queue_name: str) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                "SELECT * FROM resources WHERE queue_name=? ORDER BY slot", (queue_name,)
            ).fetchall()

    def instances(
        self,
        *,
        queue_name: str | None = None,
        include_absent: bool = False,
    ) -> list[sqlite3.Row]:
        """Return resource slots with any active job currently assigned to them."""
        sql = """
            SELECT
              resource.*,
              job.id AS job_id,
              job.task_name AS task_name,
              job.status AS job_status,
              job.attempt_count AS attempt_count
            FROM resources AS resource
            LEFT JOIN jobs AS job
              ON job.current_resource = resource.id
             AND job.status IN ('PROVISIONING', 'PREPARING', 'RUNNING')
        """
        clauses = []
        params: list[str] = []
        if queue_name:
            clauses.append("resource.queue_name = ?")
            params.append(queue_name)
        if not include_absent:
            clauses.append("resource.status IN ('PROVISIONING', 'PREPARING', 'READY', 'BUSY')")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY resource.queue_name, resource.slot"
        with self.connect() as connection:
            return connection.execute(sql, params).fetchall()

    def update_resource(self, resource_id: str, status: str, *, error: str | None = None, idle_since=None) -> None:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE resources SET status=?, error=?, idle_since=?, updated_at=? WHERE id=?",
                (status, error, idle_since, time.time(), resource_id),
            )

    def record_resource_observation(
        self,
        resource_id: str,
        *,
        vm_state: str,
        queued_resource_state: str,
        observed_at: float,
        error: str | None = None,
        expected_identity: dict | None = None,
    ) -> bool:
        """Persist evidence, rejecting delayed probes for replaced slots."""
        return bool(self.record_resource_observations([dict(
            resource_id=resource_id, vm_state=vm_state,
            queued_resource_state=queued_resource_state, observed_at=observed_at,
            error=error, expected_identity=expected_identity)]))

    @staticmethod
    def _observation_identity(connection, resource_id: str) -> dict | None:
        row = connection.execute("""
            SELECT r.tpu_name, r.generation, r.queue_name, q.config_hash, q.config_json
            FROM resources r JOIN queues q ON q.name=r.queue_name WHERE r.id=?
            """, (resource_id,)).fetchone()
        if row is None:
            return None
        tpu = json.loads(row['config_json']).get('tpu', {})
        return {key: row[key] for key in ('tpu_name', 'generation', 'queue_name', 'config_hash')} | {
            key: tpu.get(key) for key in ('project', 'zone', 'accelerator')}

    def resource_observation_identity(self, resource_id: str) -> dict | None:
        connection = self.connect()
        try:
            return self._observation_identity(connection, resource_id)
        finally:
            connection.close()

    def record_resource_observations(self, observations: list[dict]) -> int:
        """Atomically persist monotonic evidence; return number accepted.

        Callers doing remote I/O should capture expected_identity before probing.
        Legacy callers without it are bound to the current identity at write time.
        Equal timestamps may attach an error but cannot clear an existing error.
        """
        if not observations:
            return 0
        accepted = 0
        with self.transaction() as connection:
            for observation in observations:
                seen = observation['observed_at']
                if type(seen) not in (int, float) or not math.isfinite(seen):
                    raise ValueError('observation timestamp must be finite')
                identity = self._observation_identity(connection, observation['resource_id'])
                if identity is None or (observation.get('expected_identity') is not None
                                        and observation['expected_identity'] != identity):
                    continue
                payload = {**observation, 'identity_json': json.dumps(identity, sort_keys=True)}
                cursor = connection.execute(
                """
                INSERT INTO resource_observations(
                  resource_id, vm_state, queued_resource_state, observed_at, error, identity_json
                ) VALUES (:resource_id, :vm_state, :queued_resource_state, :observed_at, :error, :identity_json)
                ON CONFLICT(resource_id) DO UPDATE SET
                  vm_state=excluded.vm_state,
                  queued_resource_state=excluded.queued_resource_state,
                  observed_at=excluded.observed_at,
                  error=excluded.error,
                  identity_json=excluded.identity_json
                WHERE resource_observations.identity_json IS NOT excluded.identity_json
                   OR excluded.observed_at > resource_observations.observed_at
                   OR (excluded.observed_at = resource_observations.observed_at
                       AND excluded.error IS NOT NULL AND resource_observations.error IS NULL)
                """,
                payload,
                )
                accepted += cursor.rowcount
        return accepted

    def resource_observations(self) -> dict[str, sqlite3.Row]:
        connection = self.connect()
        try:
            connection.execute('BEGIN')
            rows = connection.execute(
                "SELECT * FROM resource_observations ORDER BY resource_id"
            ).fetchall()
            return {row["resource_id"]: row for row in rows
                    if row['identity_json'] is not None and json.loads(row['identity_json']) ==
                    self._observation_identity(connection, row['resource_id'])}
        finally:
            connection.close()

    def set_experiment_lifecycle(
        self,
        experiment_id: str,
        lifecycle: str,
        *,
        note: str | None = None,
        now: float | None = None,
    ) -> None:
        if lifecycle not in {"ACTIVE", "PAUSED", "COMPLETED", "ABANDONED"}:
            raise ValueError(f"invalid experiment lifecycle: {lifecycle}")
        now = now or time.time()
        completed_at = now if lifecycle == "COMPLETED" else None
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO experiment_states(
                  experiment_id, lifecycle, completed_at, note, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id) DO UPDATE SET
                  lifecycle=excluded.lifecycle,
                  completed_at=excluded.completed_at,
                  note=excluded.note,
                  updated_at=excluded.updated_at
                """,
                (experiment_id, lifecycle, completed_at, note, now),
            )

    def experiment_states(self) -> dict[str, sqlite3.Row]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM experiment_states ORDER BY experiment_id"
            ).fetchall()
        return {row["experiment_id"]: row for row in rows}

    def attach_experiment_job(
        self,
        experiment_id: str,
        job_id: str,
        role: str,
        *,
        now: float | None = None,
    ) -> None:
        if role not in {"WORKLOAD", "CAPACITY_REQUEST", "FINALIZER"}:
            raise ValueError(f"invalid experiment job role: {role}")
        now = now or time.time()
        with self.transaction() as connection:
            job_exists = connection.execute(
                "SELECT 1 FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if job_exists is None:
                raise ValueError(f"job not found: {job_id}")
            connection.execute(
                """
                INSERT INTO experiment_jobs(
                  experiment_id, job_id, role, attached_at, detached_at
                ) VALUES (?, ?, ?, ?, NULL)
                ON CONFLICT(experiment_id, job_id) DO UPDATE SET
                  role=excluded.role,
                  attached_at=excluded.attached_at,
                  detached_at=NULL
                """,
                (experiment_id, job_id, role, now),
            )

    def detach_experiment_job(
        self,
        experiment_id: str,
        job_id: str,
        *,
        now: float | None = None,
    ) -> bool:
        with self.transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE experiment_jobs SET detached_at=?
                WHERE experiment_id=? AND job_id=? AND detached_at IS NULL
                """,
                (now or time.time(), experiment_id, job_id),
            )
        return cursor.rowcount > 0

    def experiment_jobs(self, *, include_detached: bool = False) -> list[sqlite3.Row]:
        sql = """
            SELECT link.*, job.task_name, job.queue_name, job.status,
                   job.current_resource, job.attempt_count, job.last_error
            FROM experiment_jobs AS link
            JOIN jobs AS job ON job.id=link.job_id
        """
        if not include_detached:
            sql += " WHERE link.detached_at IS NULL"
        sql += " ORDER BY link.experiment_id, link.attached_at, link.job_id"
        with self.connect() as connection:
            return connection.execute(sql).fetchall()

    def record_workload_heartbeat(
        self,
        experiment_id: str,
        *,
        job_id: str | None,
        phase: str,
        completed_units: int | None = None,
        total_units: int | None = None,
        detail: str | None = None,
        observed_at: float | None = None,
    ) -> None:
        with self.transaction() as connection:
            if job_id and connection.execute(
                "SELECT 1 FROM jobs WHERE id=?", (job_id,)
            ).fetchone() is None:
                raise ValueError(f"job not found: {job_id}")
            connection.execute(
                """
                INSERT INTO workload_heartbeats(
                  experiment_id, job_id, observed_at, phase,
                  completed_units, total_units, detail
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id, job_id, observed_at or time.time(), phase,
                    completed_units, total_units, detail,
                ),
            )

    def latest_workload_heartbeats(self) -> dict[str, sqlite3.Row]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT heartbeat.*
                FROM workload_heartbeats AS heartbeat
                JOIN (
                  SELECT experiment_id, MAX(id) AS id
                  FROM workload_heartbeats
                  GROUP BY experiment_id
                ) AS latest ON latest.id=heartbeat.id
                ORDER BY heartbeat.experiment_id
                """
            ).fetchall()
        return {row["experiment_id"]: row for row in rows}

    @staticmethod
    def _validate_shard_ids(shard_ids: list[str]) -> list[str]:
        normalized = list(dict.fromkeys(str(shard_id) for shard_id in shard_ids))
        if not normalized:
            raise ValueError("at least one shard ID is required")
        for shard_id in normalized:
            if not shard_id or len(shard_id) > 256:
                raise ValueError("shard IDs must contain 1 to 256 characters")
            if any(character.isspace() or ord(character) < 32 for character in shard_id):
                raise ValueError(f"invalid shard ID {shard_id!r}: whitespace is not allowed")
        return normalized

    def register_experiment_shards(
        self,
        experiment_id: str,
        shard_ids: list[str],
        *,
        now: float | None = None,
    ) -> int:
        """Idempotently register an explicit shard manifest in local state."""
        shard_ids = self._validate_shard_ids(shard_ids)
        now = now or time.time()
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO experiment_states(
                  experiment_id, lifecycle, updated_at
                ) VALUES (?, 'ACTIVE', ?)
                """,
                (experiment_id, now),
            )
            inserted = 0
            for shard_id in shard_ids:
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO experiment_shards(
                      experiment_id, shard_id, status, created_at, updated_at
                    ) VALUES (?, ?, 'PENDING', ?, ?)
                    """,
                    (experiment_id, shard_id, now, now),
                )
                inserted += cursor.rowcount
            return inserted

    @staticmethod
    def _expire_shard_claims_in_transaction(
        connection: sqlite3.Connection,
        *,
        experiment_id: str,
        now: float,
    ) -> int:
        expired = connection.execute(
            """
            SELECT shard.current_attempt_id, shard.current_claim_token,
                   shard.shard_id
            FROM experiment_shards AS shard
            JOIN shard_attempts AS attempt ON attempt.id=shard.current_attempt_id
            WHERE shard.experiment_id=? AND shard.status='CLAIMED'
              AND attempt.outcome='CLAIMED' AND attempt.lease_expires_at <= ?
            """,
            (experiment_id, now),
        ).fetchall()
        for row in expired:
            connection.execute(
                """
                UPDATE shard_attempts
                SET outcome='EXPIRED', ended_at=?,
                    detail=COALESCE(detail, 'claim lease expired')
                WHERE id=? AND outcome='CLAIMED'
                """,
                (now, row["current_attempt_id"]),
            )
            connection.execute(
                """
                UPDATE experiment_shards
                SET status='PENDING', current_attempt_id=NULL,
                    current_claim_token=NULL, updated_at=?
                WHERE experiment_id=? AND shard_id=?
                  AND current_claim_token=?
                """,
                (
                    now,
                    experiment_id,
                    row["shard_id"],
                    row["current_claim_token"],
                ),
            )
        return len(expired)

    @staticmethod
    def _release_shard_claims_for_job_attempt_in_transaction(
        connection: sqlite3.Connection,
        *,
        job_id: str,
        job_attempt_number: int,
        now: float,
        detail: str,
    ) -> int:
        claims = connection.execute(
            """
            SELECT claim.id, claim.experiment_id, claim.shard_id,
                   claim.claim_token
            FROM shard_attempts AS claim
            JOIN experiment_shards AS shard
              ON shard.current_attempt_id=claim.id
             AND shard.current_claim_token=claim.claim_token
            WHERE claim.job_id=? AND claim.job_attempt_number=?
              AND claim.outcome='CLAIMED' AND shard.status='CLAIMED'
            """,
            (job_id, job_attempt_number),
        ).fetchall()
        for claim in claims:
            connection.execute(
                """
                UPDATE shard_attempts
                SET outcome='JOB_ATTEMPT_ENDED', ended_at=?, detail=?
                WHERE id=? AND outcome='CLAIMED'
                """,
                (now, detail, claim["id"]),
            )
            connection.execute(
                """
                UPDATE experiment_shards
                SET status='PENDING', current_attempt_id=NULL,
                    current_claim_token=NULL, updated_at=?
                WHERE experiment_id=? AND shard_id=?
                  AND current_claim_token=?
                """,
                (
                    now,
                    claim["experiment_id"],
                    claim["shard_id"],
                    claim["claim_token"],
                ),
            )
        return len(claims)

    def expire_shard_claims(
        self,
        experiment_id: str,
        *,
        now: float | None = None,
    ) -> int:
        with self.transaction() as connection:
            return self._expire_shard_claims_in_transaction(
                connection, experiment_id=experiment_id, now=now or time.time()
            )

    def claim_experiment_shard(
        self,
        experiment_id: str,
        *,
        job_id: str,
        job_attempt_number: int,
        lease_seconds: int,
        shard_id: str | None = None,
        now: float | None = None,
    ) -> sqlite3.Row | None:
        """Atomically claim one shard and snapshot its TPU provenance."""
        if lease_seconds <= 0:
            raise ValueError("shard lease must be greater than zero")
        if shard_id is not None:
            shard_id = self._validate_shard_ids([shard_id])[0]
        now = now or time.time()
        with self.transaction() as connection:
            experiment = connection.execute(
                "SELECT lifecycle FROM experiment_states WHERE experiment_id=?",
                (experiment_id,),
            ).fetchone()
            if experiment is None:
                raise ValueError(f"experiment not found: {experiment_id}")
            if experiment["lifecycle"] != "ACTIVE":
                raise ValueError(
                    f"experiment {experiment_id} is {experiment['lifecycle']}; expected ACTIVE"
                )
            link = connection.execute(
                """
                SELECT role FROM experiment_jobs
                WHERE experiment_id=? AND job_id=? AND detached_at IS NULL
                """,
                (experiment_id, job_id),
            ).fetchone()
            if link is None or link["role"] != "WORKLOAD":
                raise ValueError(
                    f"job {job_id} is not attached to {experiment_id} as WORKLOAD"
                )
            attempt = connection.execute(
                """
                SELECT attempt.status AS attempt_status, attempt.resource_id,
                       resource.queue_name, resource.tpu_name, queue.config_json
                FROM attempts AS attempt
                LEFT JOIN resources AS resource ON resource.id=attempt.resource_id
                LEFT JOIN queues AS queue ON queue.name=resource.queue_name
                WHERE attempt.job_id=? AND attempt.number=?
                """,
                (job_id, job_attempt_number),
            ).fetchone()
            if attempt is None:
                raise ValueError(
                    f"job attempt not found: {job_id} attempt {job_attempt_number}"
                )
            if attempt["attempt_status"] != "RUNNING":
                raise ValueError(
                    f"job {job_id} attempt {job_attempt_number} is not RUNNING"
                )

            self._expire_shard_claims_in_transaction(
                connection, experiment_id=experiment_id, now=now
            )
            if shard_id is None:
                shard = connection.execute(
                    """
                    SELECT * FROM experiment_shards
                    WHERE experiment_id=? AND status='PENDING'
                    ORDER BY shard_id LIMIT 1
                    """,
                    (experiment_id,),
                ).fetchone()
            else:
                shard = connection.execute(
                    """
                    SELECT * FROM experiment_shards
                    WHERE experiment_id=? AND shard_id=?
                    """,
                    (experiment_id, shard_id),
                ).fetchone()
                if shard is None:
                    raise ValueError(
                        f"shard not found: {experiment_id}/{shard_id}"
                    )
                if shard["status"] != "PENDING":
                    raise ValueError(
                        f"shard {experiment_id}/{shard_id} is {shard['status']}"
                    )
            if shard is None:
                return None

            queue_config = {}
            if attempt["config_json"]:
                try:
                    queue_config = json.loads(attempt["config_json"])
                except (json.JSONDecodeError, TypeError):
                    queue_config = {}
            tpu_config = queue_config.get("tpu", {})
            zone = tpu_config.get("zone")
            region = zone.rsplit("-", 1)[0] if zone and "-" in zone else None
            spot = tpu_config.get("spot")
            claim_token = uuid.uuid4().hex
            cursor = connection.execute(
                """
                INSERT INTO shard_attempts(
                  experiment_id, shard_id, claim_token, job_id,
                  job_attempt_number, resource_id, queue_name, tpu_name,
                  zone, region, spot, claimed_at, lease_expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    shard["shard_id"],
                    claim_token,
                    job_id,
                    job_attempt_number,
                    attempt["resource_id"],
                    attempt["queue_name"],
                    attempt["tpu_name"],
                    zone,
                    region,
                    int(spot) if spot is not None else None,
                    now,
                    now + lease_seconds,
                ),
            )
            shard_attempt_id = cursor.lastrowid
            connection.execute(
                """
                UPDATE experiment_shards
                SET status='CLAIMED', current_attempt_id=?,
                    current_claim_token=?, updated_at=?
                WHERE experiment_id=? AND shard_id=? AND status='PENDING'
                """,
                (
                    shard_attempt_id,
                    claim_token,
                    now,
                    experiment_id,
                    shard["shard_id"],
                ),
            )
            return connection.execute(
                "SELECT * FROM shard_attempts WHERE id=?", (shard_attempt_id,)
            ).fetchone()

    def heartbeat_shard_claim(
        self,
        claim_token: str,
        *,
        lease_seconds: int,
        now: float | None = None,
    ) -> sqlite3.Row:
        if lease_seconds <= 0:
            raise ValueError("shard lease must be greater than zero")
        now = now or time.time()
        with self.transaction() as connection:
            attempt = connection.execute(
                "SELECT * FROM shard_attempts WHERE claim_token=?", (claim_token,)
            ).fetchone()
            if attempt is None:
                raise ValueError("shard claim not found")
            if attempt["outcome"] != "CLAIMED":
                raise ValueError(f"shard claim is no longer active: {attempt['outcome']}")
            if attempt["lease_expires_at"] <= now:
                raise ValueError("shard claim lease expired")
            connection.execute(
                "UPDATE shard_attempts SET lease_expires_at=? WHERE id=?",
                (now + lease_seconds, attempt["id"]),
            )
            return connection.execute(
                "SELECT * FROM shard_attempts WHERE id=?", (attempt["id"],)
            ).fetchone()

    def complete_shard_claim(
        self,
        claim_token: str,
        *,
        output_uri: str | None = None,
        output_checksum: str | None = None,
        detail: str | None = None,
        now: float | None = None,
    ) -> sqlite3.Row:
        now = now or time.time()
        with self.transaction() as connection:
            attempt = connection.execute(
                "SELECT * FROM shard_attempts WHERE claim_token=?", (claim_token,)
            ).fetchone()
            if attempt is None:
                raise ValueError("shard claim not found")
            if attempt["outcome"] == "SUCCEEDED":
                expected = (
                    attempt["output_uri"],
                    attempt["output_checksum"],
                    attempt["detail"],
                )
                received = (output_uri, output_checksum, detail)
                if received != expected:
                    raise ValueError("completed shard claim was reported with different metadata")
                return attempt
            if attempt["outcome"] != "CLAIMED":
                raise ValueError(f"shard claim is no longer active: {attempt['outcome']}")
            if attempt["lease_expires_at"] <= now:
                raise ValueError("shard claim lease expired")
            shard = connection.execute(
                """
                SELECT * FROM experiment_shards
                WHERE experiment_id=? AND shard_id=?
                """,
                (attempt["experiment_id"], attempt["shard_id"]),
            ).fetchone()
            if shard["current_claim_token"] != claim_token:
                raise ValueError("shard claim was superseded")
            connection.execute(
                """
                UPDATE shard_attempts
                SET outcome='SUCCEEDED', ended_at=?, output_uri=?,
                    output_checksum=?, detail=?
                WHERE id=?
                """,
                (now, output_uri, output_checksum, detail, attempt["id"]),
            )
            connection.execute(
                """
                UPDATE experiment_shards
                SET status='SUCCEEDED', current_attempt_id=NULL,
                    current_claim_token=NULL, completed_attempt_id=?, updated_at=?
                WHERE experiment_id=? AND shard_id=?
                """,
                (
                    attempt["id"],
                    now,
                    attempt["experiment_id"],
                    attempt["shard_id"],
                ),
            )
            return connection.execute(
                "SELECT * FROM shard_attempts WHERE id=?", (attempt["id"],)
            ).fetchone()

    def fail_shard_claim(
        self,
        claim_token: str,
        *,
        detail: str,
        retryable: bool = True,
        now: float | None = None,
    ) -> sqlite3.Row:
        now = now or time.time()
        with self.transaction() as connection:
            attempt = connection.execute(
                "SELECT * FROM shard_attempts WHERE claim_token=?", (claim_token,)
            ).fetchone()
            if attempt is None:
                raise ValueError("shard claim not found")
            expected_outcome = "FAILED_RETRYABLE" if retryable else "FAILED_TERMINAL"
            if attempt["outcome"] == expected_outcome:
                if attempt["detail"] != detail:
                    raise ValueError("failed shard claim was reported with different metadata")
                return attempt
            if attempt["outcome"] != "CLAIMED":
                raise ValueError(f"shard claim is no longer active: {attempt['outcome']}")
            if attempt["lease_expires_at"] <= now:
                raise ValueError("shard claim lease expired")
            shard = connection.execute(
                """
                SELECT * FROM experiment_shards
                WHERE experiment_id=? AND shard_id=?
                """,
                (attempt["experiment_id"], attempt["shard_id"]),
            ).fetchone()
            if shard["current_claim_token"] != claim_token:
                raise ValueError("shard claim was superseded")
            connection.execute(
                """
                UPDATE shard_attempts SET outcome=?, ended_at=?, detail=? WHERE id=?
                """,
                (expected_outcome, now, detail, attempt["id"]),
            )
            connection.execute(
                """
                UPDATE experiment_shards
                SET status=?, current_attempt_id=NULL,
                    current_claim_token=NULL, updated_at=?
                WHERE experiment_id=? AND shard_id=?
                """,
                (
                    "PENDING" if retryable else "FAILED",
                    now,
                    attempt["experiment_id"],
                    attempt["shard_id"],
                ),
            )
            return connection.execute(
                "SELECT * FROM shard_attempts WHERE id=?", (attempt["id"],)
            ).fetchone()

    def experiment_shards(self, experiment_id: str) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT shard.*, provenance.job_id,
                       provenance.job_attempt_number,
                       COALESCE(provenance.resource_id, external.resource_id) AS resource_id,
                       COALESCE(provenance.queue_name, resource.queue_name) AS queue_name,
                       COALESCE(provenance.tpu_name, external.tpu_name) AS tpu_name,
                       COALESCE(provenance.zone, external.zone) AS zone,
                       COALESCE(provenance.region, substr(external.zone,1,length(external.zone)-2)) AS region,
                       provenance.spot,
                       COALESCE(provenance.claimed_at, external.created_at) AS claimed_at,
                       COALESCE(provenance.lease_expires_at, external.lease_expires_at) AS lease_expires_at,
                       provenance.ended_at,
                       COALESCE(provenance.outcome, external.state) AS outcome,
                       COALESCE(provenance.output_uri, external.output_uri) AS output_uri,
                       COALESCE(provenance.output_checksum, external.output_checksum) AS output_checksum,
                       COALESCE(provenance.detail, external.detail) AS detail,
                       external.run_id AS external_run_id
                FROM experiment_shards AS shard
                LEFT JOIN shard_attempts AS provenance
                  ON provenance.id=COALESCE(
                    shard.completed_attempt_id, shard.current_attempt_id
                  )
                LEFT JOIN external_runs AS external
                  ON external.claim_token=shard.current_claim_token
                LEFT JOIN resources AS resource ON resource.id=external.resource_id
                WHERE shard.experiment_id=?
                ORDER BY shard.shard_id
                """,
                (experiment_id,),
            ).fetchall()

    def experiment_shard_summary(
        self, experiment_id: str
    ) -> dict[str, int | float | None]:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(status='PENDING') AS pending,
                       SUM(status='CLAIMED') AS claimed,
                       SUM(status='SUCCEEDED') AS succeeded,
                       SUM(status='FAILED') AS failed,
                       MAX(updated_at) AS updated_at
                FROM experiment_shards WHERE experiment_id=?
                """,
                (experiment_id,),
            ).fetchone()
        return {
            "total": row["total"],
            "pending": row["pending"] or 0,
            "claimed": row["claimed"] or 0,
            "succeeded": row["succeeded"] or 0,
            "failed": row["failed"] or 0,
            "updated_at": row["updated_at"],
        }

    def shard_attempts(
        self,
        experiment_id: str,
        *,
        shard_id: str | None = None,
    ) -> list[sqlite3.Row]:
        sql = "SELECT * FROM shard_attempts WHERE experiment_id=?"
        params: list[str] = [experiment_id]
        if shard_id is not None:
            sql += " AND shard_id=?"
            params.append(shard_id)
        sql += " ORDER BY id"
        with self.connect() as connection:
            return connection.execute(sql, params).fetchall()

    def mark_queue(self, name: str, status: str, *, pid: int | None = None, error: str | None = None) -> None:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE queues SET status=?, supervisor_pid=?, error=?, updated_at=? WHERE name=?",
                (status, pid, error, time.time(), name),
            )

    def queue(self, name: str) -> sqlite3.Row | None:
        with self.connect() as connection:
            return connection.execute("SELECT * FROM queues WHERE name=?", (name,)).fetchone()

    def queues(self) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute("SELECT * FROM queues ORDER BY name").fetchall()

    def eligible_queues(self, job_id: str) -> list[str]:
        """Return the queues allowed to claim this job, in stable name order."""
        with self.connect() as connection:
            return [
                row["queue_name"]
                for row in connection.execute(
                    "SELECT queue_name FROM job_queues WHERE job_id=? ORDER BY queue_name",
                    (job_id,),
                ).fetchall()
            ]

    def jobs(
        self,
        *,
        queue_name: str | None = None,
        job_id: str | None = None,
        include_archived: bool = True,
    ) -> list[sqlite3.Row]:
        sql = "SELECT * FROM jobs"
        params: list[str] = []
        clauses = []
        if queue_name:
            clauses.append(
                "EXISTS (SELECT 1 FROM job_queues AS eligible "
                "WHERE eligible.job_id=jobs.id AND eligible.queue_name=?)"
            )
            params.append(queue_name)
        if job_id:
            clauses.append("id=?")
            params.append(job_id)
        if not include_archived:
            clauses.append("archived_at IS NULL")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY submitted_at, submission_order, id"
        with self.connect() as connection:
            return connection.execute(sql, params).fetchall()

    def archive_jobs(
        self,
        job_ids: list[str] | None = None,
        *,
        queue_name: str | None = None,
    ) -> list[str]:
        """Hide terminal jobs from the default status view without deleting history."""
        with self.transaction() as connection:
            clauses = ["archived_at IS NULL"]
            params: list[str] = []
            if job_ids is not None:
                if not job_ids:
                    return []
                placeholders = ",".join("?" for _ in job_ids)
                clauses.append(f"id IN ({placeholders})")
                params.extend(job_ids)
            else:
                placeholders = ",".join("?" for _ in TERMINAL_STATES)
                clauses.append(f"status IN ({placeholders})")
                params.extend(sorted(TERMINAL_STATES))
            if queue_name:
                clauses.append(
                    "EXISTS (SELECT 1 FROM job_queues AS eligible "
                    "WHERE eligible.job_id=jobs.id AND eligible.queue_name=?)"
                )
                params.append(queue_name)
            rows = connection.execute(
                "SELECT id, status FROM jobs WHERE " + " AND ".join(clauses), params
            ).fetchall()
            found = {row["id"] for row in rows}
            if job_ids is not None:
                missing = [job_id for job_id in job_ids if job_id not in found]
                if missing:
                    raise ValueError(f"job not found or already cleaned: {', '.join(missing)}")
            nonterminal = [row["id"] for row in rows if row["status"] not in TERMINAL_STATES]
            if nonterminal:
                raise ValueError(f"cannot clean non-terminal job(s): {', '.join(nonterminal)}")
            archived = [row["id"] for row in rows]
            if archived:
                placeholders = ",".join("?" for _ in archived)
                connection.execute(
                    f"UPDATE jobs SET archived_at=? WHERE id IN ({placeholders})",
                    [time.time(), *archived],
                )
            return archived

    def cancel_job(self, job_id: str) -> str:
        with self.transaction() as connection:
            row = connection.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise ValueError(f"job not found: {job_id}")
            if row["status"] in TERMINAL_STATES:
                return row["status"]
            if row["status"] in ACTIVE_STATES:
                raise ValueError(f"cannot cancel active job {job_id}; stop its queue first")
            connection.execute(
                """
                UPDATE jobs
                SET status='CANCELLED', next_attempt_at=NULL, current_resource=NULL,
                    last_error='cancelled by user'
                WHERE id=?
                """,
                (job_id,),
            )
            return "CANCELLED"

    def requeue_job(self, job_id: str) -> str:
        """Schedule a terminal job again with a fresh retry window.

        Attempt rows, attempt numbering, and the immutable input snapshot are
        retained. The retry clock is cleared here and starts again only when a
        queue supervisor next reserves the job.
        """
        with self.transaction() as connection:
            job = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if job is None:
                raise ValueError(f"job not found: {job_id}")
            if job["status"] not in REQUEUEABLE_STATES:
                allowed = ", ".join(sorted(REQUEUEABLE_STATES))
                raise ValueError(
                    f"cannot requeue job {job_id} from {job['status']}; "
                    f"expected one of: {allowed}"
                )

            dependency_states = [
                row["status"]
                for row in connection.execute(
                    """
                    SELECT parent.status FROM dependencies dep
                    JOIN jobs parent ON parent.id = dep.depends_on_job_id
                    WHERE dep.job_id = ?
                    """,
                    (job_id,),
                ).fetchall()
            ]
            status = (
                "QUEUED"
                if not dependency_states
                or all(state == "SUCCEEDED" for state in dependency_states)
                else "WAITING"
            )
            previous_error = job["last_error"]
            detail = f"manually requeued from {job['status']}"
            if previous_error:
                detail += f"; previous error: {previous_error}"
            connection.execute(
                """
                UPDATE jobs SET
                  status=?, first_dispatched_at=NULL, retry_deadline=NULL,
                  next_attempt_at=NULL, current_resource=NULL, last_error=?,
                  archived_at=NULL
                WHERE id=?
                """,
                (status, detail, job_id),
            )
            return status

    def active_job_count(self, queue_name: str) -> int:
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT COUNT(*) AS count FROM jobs AS job
                JOIN resources AS resource ON resource.id=job.current_resource
                WHERE resource.queue_name=?
                  AND job.status IN ('PROVISIONING','PREPARING','RUNNING')
                """,
                (queue_name,),
            ).fetchone()["count"]

    def attempts(self, job_id: str) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                "SELECT * FROM attempts WHERE job_id=? ORDER BY number", (job_id,)
            ).fetchall()
