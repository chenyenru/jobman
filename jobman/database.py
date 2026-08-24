from __future__ import annotations

import json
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
                    UNIQUE(queue_name, slot)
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
                CREATE INDEX IF NOT EXISTS attempts_job_idx ON attempts(job_id, number);
                """
            )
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
    ) -> None:
        with self.transaction() as connection:
            for slot in range(capacity):
                resource_id = f"{queue_name}:{slot}"
                safe_name = tpu_resource_name(
                    user,
                    queue_name,
                    slot,
                    index_start=resource_index_start,
                )
                connection.execute(
                    """
                    INSERT INTO resources(id, queue_name, slot, tpu_name)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                      tpu_name=excluded.tpu_name
                    WHERE resources.status='ABSENT'
                    """,
                    (resource_id, queue_name, slot, safe_name),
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

    def create_submission(self, queue_name: str, entries: list[dict], *, user: str) -> list[str]:
        group = with_user_prefix(user, f"s-{uuid.uuid4().hex[:12]}")
        now = time.time()
        ids_by_alias = {
            entry["submission_id"]: with_user_prefix(
                user, entry.get("job_id", f"j-{uuid.uuid4().hex[:12]}")
            )
            for entry in entries
        }
        with self.transaction() as connection:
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
                "SELECT id FROM jobs WHERE queue_name = ? AND status = 'WAITING'", (queue_name,)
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
                UPDATE jobs SET status='FAILED', last_error=COALESCE(last_error, 'retry deadline expired')
                WHERE queue_name=? AND status='RETRY_WAIT' AND retry_deadline <= ?
                """,
                (queue_name, now),
            )

    def has_dispatchable_job(self, queue_name: str, now: float | None = None) -> bool:
        now = now or time.time()
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT 1 FROM jobs
                WHERE queue_name=? AND (
                  status='QUEUED' OR
                  (status='RETRY_WAIT' AND next_attempt_at <= ? AND retry_deadline > ?)
                ) LIMIT 1
                """,
                (queue_name, now, now),
            ).fetchone() is not None

    def reserve_job(self, queue_name: str, resource_id: str, retry_seconds: Callable[[str], int]) -> sqlite3.Row | None:
        now = time.time()
        with self.transaction() as connection:
            row = connection.execute(
                """
                SELECT * FROM jobs
                WHERE queue_name=? AND (
                  status='QUEUED' OR
                  (status='RETRY_WAIT' AND next_attempt_at <= ? AND retry_deadline > ?)
                ) ORDER BY submitted_at, submission_order, id LIMIT 1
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
            return connection.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()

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
                "SELECT * FROM jobs WHERE queue_name=? AND status IN ('PROVISIONING','PREPARING','RUNNING')",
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
        return recovered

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
                "UPDATE resources SET status=?, error=?, idle_since=? WHERE id=?",
                (status, error, idle_since, resource_id),
            )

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
            clauses.append("queue_name=?")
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
                clauses.append("queue_name=?")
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
                "SELECT COUNT(*) AS count FROM jobs WHERE queue_name=? AND status IN ('PROVISIONING','PREPARING','RUNNING')",
                (queue_name,),
            ).fetchone()["count"]

    def attempts(self, job_id: str) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                "SELECT * FROM attempts WHERE job_id=? ORDER BY number", (job_id,)
            ).fetchall()
