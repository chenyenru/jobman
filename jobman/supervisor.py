from __future__ import annotations

import errno
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import random
import signal
import sqlite3
import threading
import time
from pathlib import Path

from jobman.cloud import (
    CloudError,
    CloudRuntime,
    PermanentCloudError,
    ProvisionCancelled,
    ProvisionTimeout,
)
from jobman.config import LoadedQueue, load_queue, parse_duration
from jobman.controller import ControllerWorkload
from jobman.database import Database


class QueueSupervisor:
    def __init__(
        self,
        queue: LoadedQueue,
        database: Database | None = None,
        *,
        adopt_existing: bool = False,
    ):
        self.queue = queue
        self.config = queue.config
        self.database = database or Database()
        self.cloud = CloudRuntime(queue)
        self.cloud.zone_listing_dir = self.database.root / "zone-listings"
        self.adopt_existing = adopt_existing
        self.stop_event = threading.Event()
        self.fatal_error: str | None = None
        log_dir = self.database.root / "queues" / self.config.name
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = log_dir
        self.logger = logging.getLogger(f"jobman.queue.{self.config.name}")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
            file_handler = RotatingFileHandler(
                log_dir / "supervisor.log", maxBytes=8 * 1024 * 1024, backupCount=3
            )
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(formatter)
            self.logger.addHandler(stream_handler)

    def _queue_is_stopping(self) -> bool:
        row = self.database.queue(self.config.name)
        return self.stop_event.is_set() or row is None or row["status"] == "STOPPING"

    @staticmethod
    def _backoff(attempt_count: int) -> float:
        base = min(30 * (2 ** max(0, attempt_count)), 600)
        return min(base * random.uniform(0.8, 1.2), 600)

    def _prepare_with_retries(
        self,
        name: str,
        log_dir: Path,
        *,
        deadline: float,
    ) -> None:
        """Retry preparation failures on the same TPU within bounded limits."""
        retries = 0
        while True:
            try:
                self.cloud.prepare(name, log_dir)
                return
            except PermanentCloudError as exc:
                now = time.time()
                if retries >= self.config.prepare_retries or now >= deadline:
                    raise
                delay = min(self._backoff(retries), max(0.0, deadline - now))
                retries += 1
                self.logger.warning(
                    "preparation for TPU %s failed (%s); retry %s/%s in %.1fs",
                    name,
                    exc,
                    retries,
                    self.config.prepare_retries,
                    delay,
                )
                if self.stop_event.wait(delay):
                    raise ProvisionCancelled from exc

    def _delete_resource(self, resource_id: str, name: str) -> bool:
        self.database.release_capacity_request(resource_id)
        try:
            self.cloud.delete(name)
        except Exception as exc:
            self.logger.error("could not delete resource %s: %s", name, exc)
            detail = f"could not delete TPU {name}: {exc}"
            self.database.update_resource(resource_id, "ERROR", error=detail)
            if (
                isinstance(exc, CloudError)
                and not isinstance(exc, PermanentCloudError)
                and not self._queue_is_stopping()
            ):
                self.logger.warning("slot %s quarantined; cleanup will be retried", name)
                return False
            self.fatal_error = detail
            self.stop_event.set()
            return False
        self.database.update_resource(resource_id, "ABSENT")
        return True

    def _controller_environment(
        self,
        *,
        name: str,
        job_id: str,
        attempt: int,
        task: dict,
        snapshot_dir: Path,
    ) -> dict[str, str]:
        environment = os.environ.copy()
        environment.update(
            {key: str(value) for key, value in self.config.environment.items()}
        )
        environment.update(
            {key: str(value) for key, value in task.get("environment", {}).items()}
        )
        environment.update(
            {
                "JOB_ID": job_id,
                "ATTEMPT": str(attempt),
                "TPU_NAME": name,
                "TPU_ZONE": self.config.tpu.zone,
                "TPU_WORKER_COUNT": str(self.cloud.num_workers),
                "BUCKET_MOUNT": self.config.storage.mount,
                "JOBMAN_QUEUE_NAME": self.config.name,
                "JOBMAN_STATE_DIR": str(self.database.root),
                "JOBMAN_SNAPSHOT_DIR": str(snapshot_dir),
            }
        )
        return environment

    def _start_controller(
        self,
        *,
        name: str,
        job_id: str,
        attempt: int,
        task: dict,
        snapshot_dir: Path,
        log_dir: Path,
    ) -> tuple[threading.Event, threading.Thread] | None:
        if not task.get("controller"):
            return None
        stop_event = threading.Event()
        workload = ControllerWorkload(
            database=self.database,
            job_id=job_id,
            attempt=attempt,
            task=task,
            snapshot_dir=snapshot_dir,
            log_dir=log_dir,
            environment=self._controller_environment(
                name=name,
                job_id=job_id,
                attempt=attempt,
                task=task,
                snapshot_dir=snapshot_dir,
            ),
            stop_event=stop_event,
            logger=self.logger,
        )
        thread = threading.Thread(
            target=workload.run,
            name=f"controller-{job_id}-{attempt}",
            daemon=True,
        )
        thread.start()
        return stop_event, thread

    def _slot(self, resource_id: str) -> None:
        resource = self.database.resource(resource_id)
        name = resource["tpu_name"]
        idle_timeout = parse_duration(self.config.idle_timeout)
        cleanup_failures = 0
        capacity_failures = 0
        while not self.stop_event.is_set():
            if self._queue_is_stopping():
                self._delete_resource(resource_id, name)
                return

            # Never assign another job until failed cleanup is reconciled.
            # Other slots can continue while this one waits for the cloud API.
            if self.database.resource(resource_id)["status"] == "ERROR":
                if not self._delete_resource(resource_id, name):
                    self.stop_event.wait(self._backoff(cleanup_failures))
                    cleanup_failures = min(cleanup_failures + 1, 5)
                    continue
            cleanup_failures = 0

            self.database.update_dependency_states(self.config.name)
            self.database.expire_retries(self.config.name)

            current = self.database.resource(resource_id)
            if (
                current["status"] == "READY"
                and self.database.has_dispatchable_job(self.config.name)
            ):
                try:
                    if not self.cloud.node_is_ready(name):
                        self.logger.info(
                            "cached READY state is stale for TPU %s; revalidating capacity",
                            name,
                        )
                        self.database.update_resource(resource_id, "ABSENT")
                        current = self.database.resource(resource_id)
                except PermanentCloudError as exc:
                    detail = str(exc)
                    self.database.update_resource(resource_id, "ERROR", error=detail)
                    self.fatal_error = detail
                    self.stop_event.set()
                    return
                except CloudError as exc:
                    self.logger.warning("could not revalidate TPU %s: %s", name, exc)
                    self._delete_resource(resource_id, name)
                    self.stop_event.wait(self._backoff(capacity_failures))
                    capacity_failures = min(capacity_failures + 1, 5)
                    continue

            if current["status"] != "READY":
                demand = self.database.request_capacity(
                    self.config.name, resource_id, parse_duration
                )
                if demand is None:
                    time.sleep(2)
                    continue
                try:
                    self.database.update_resource(resource_id, "PROVISIONING")
                    self.logger.info(
                        "requesting TPU %s for eligible job %s", name, demand["id"]
                    )
                    self.cloud.ensure_ready(
                        name,
                        deadline=demand["retry_deadline"],
                        should_stop=lambda: self._queue_is_stopping()
                        or (
                            not self.database.capacity_request_is_active(resource_id)
                            and not self.database.has_dispatchable_job(self.config.name)
                        ),
                    )
                    self.database.update_resource(resource_id, "PREPARING")
                    self.logger.info("preparing TPU %s", name)
                    self._prepare_with_retries(
                        name,
                        self.log_dir / "resources" / resource_id.replace(":", "-"),
                        deadline=demand["retry_deadline"],
                    )
                    self.database.release_capacity_request(resource_id)
                    self.database.update_resource(resource_id, "READY")
                    capacity_failures = 0
                except ProvisionCancelled:
                    self.database.release_capacity_request(resource_id)
                    self._delete_resource(resource_id, name)
                    if self._queue_is_stopping():
                        return
                    continue
                except ProvisionTimeout:
                    self.database.release_capacity_request(resource_id)
                    self.database.expire_retries(self.config.name)
                    self._delete_resource(resource_id, name)
                    continue
                except PermanentCloudError as exc:
                    detail = str(exc)
                    self.database.release_capacity_request(resource_id)
                    self.database.update_resource(resource_id, "ERROR", error=detail)
                    self.fatal_error = detail
                    self.stop_event.set()
                    return
                except CloudError as exc:
                    self.logger.warning("capacity request for TPU %s failed: %s", name, exc)
                    self.database.release_capacity_request(resource_id)
                    self._delete_resource(resource_id, name)
                    self.stop_event.wait(self._backoff(capacity_failures))
                    capacity_failures = min(capacity_failures + 1, 5)
                    continue
                except Exception as exc:
                    self.logger.exception("unexpected capacity preparation error: %s", exc)
                    self.database.release_capacity_request(resource_id)
                    self._delete_resource(resource_id, name)
                    self.stop_event.wait(self._backoff(capacity_failures))
                    capacity_failures = min(capacity_failures + 1, 5)
                    continue

            job = self.database.reserve_job(
                self.config.name, resource_id, parse_duration
            )
            if job is None:
                current = self.database.resource(resource_id)
                if current["status"] == "READY":
                    idle_since = current["idle_since"] or time.time()
                    self.database.update_resource(
                        resource_id, "READY", idle_since=idle_since
                    )
                    if time.time() - idle_since >= idle_timeout:
                        self.logger.info("deleting idle TPU %s", name)
                        self._delete_resource(resource_id, name)
                time.sleep(2)
                continue

            job_id = job["id"]
            task = json.loads(job["task_json"])
            attempt_started = False
            try:
                attempt = self.database.start_attempt(job_id, resource_id)
                attempt_started = True
                self.database.update_resource(resource_id, "BUSY")
                self.logger.info("running job %s attempt %s on %s", job_id, attempt["number"], name)
                snapshot_dir = Path(job["snapshot_dir"])
                log_dir = Path(attempt["log_dir"])
                controller = self._start_controller(
                    name=name,
                    job_id=job_id,
                    attempt=attempt["number"],
                    task=task,
                    snapshot_dir=snapshot_dir,
                    log_dir=log_dir,
                )
                try:
                    result = self.cloud.run_task(
                        name=name,
                        job_id=job_id,
                        attempt=attempt["number"],
                        task=task,
                        snapshot_dir=snapshot_dir,
                        log_dir=log_dir,
                    )
                finally:
                    if controller is not None:
                        controller_stop, controller_thread = controller
                        controller_stop.set()
                        controller_thread.join(timeout=30)
                        if controller_thread.is_alive():
                            raise RuntimeError(
                                f"controller workload for {job_id} did not stop"
                            )
                status = self.database.finish_attempt(
                    job_id,
                    outcome=result.outcome,
                    detail=result.detail,
                    worker_results=result.workers,
                    backoff_seconds=self._backoff(job["attempt_count"]),
                )
                self.logger.info("job %s attempt finished: %s -> %s", job_id, result.outcome, status)
                if result.outcome == "PREEMPTED":
                    self._delete_resource(resource_id, name)
                else:
                    self.database.update_resource(resource_id, "READY", idle_since=time.time())
            except PermanentCloudError as exc:
                detail = str(exc)
                if attempt_started:
                    self.database.finish_attempt(
                        job_id, outcome="CONFIG_ERROR", detail=detail,
                        worker_results={}, backoff_seconds=0,
                    )
                else:
                    self.database.fail_reserved_job(job_id, detail)
                self.database.update_resource(resource_id, "ERROR", error=detail)
                self.fatal_error = detail
                self.stop_event.set()
                return
            except CloudError as exc:
                if attempt_started:
                    self.database.finish_attempt(
                        job_id, outcome="INFRA_ERROR", detail=str(exc), worker_results={},
                        backoff_seconds=self._backoff(job["attempt_count"]),
                    )
                else:
                    self.database.requeue_reserved_job(job_id, str(exc), self._backoff(job["attempt_count"]))
                self._delete_resource(resource_id, name)
            except Exception as exc:
                detail = f"unexpected supervisor error: {exc}"
                self.logger.exception(detail)
                if attempt_started:
                    self.database.finish_attempt(
                        job_id, outcome="INFRA_ERROR", detail=detail, worker_results={},
                        backoff_seconds=self._backoff(job["attempt_count"]),
                    )
                else:
                    self.database.requeue_reserved_job(job_id, detail, self._backoff(job["attempt_count"]))
                self._delete_resource(resource_id, name)

    def _resume_pending_capacity(self, resource) -> bool:
        """Retain an unfinished cloud allocation with no interrupted job."""
        if resource["status"] not in {"PROVISIONING", "ERROR"}:
            return False
        vm, request = self.cloud.resource_states(resource["tpu_name"])
        if vm != "NOT_FOUND" or request not in {"PROVISIONING", "WAITING_FOR_RESOURCES", "ACCEPTED"}:
            return False
        self.database.update_resource(resource["id"], "PROVISIONING")
        self.logger.info("resuming existing capacity request %s", resource["tpu_name"])
        return True

    def _adopted_activity(self, resource_id: str) -> tuple[str, str]:
        """Read the independent observer receipt without renewing its evidence."""
        path = self.database.root / "board-worker-observations.json"
        try:
            payload = json.loads(path.read_text())
        except (FileNotFoundError, OSError, ValueError):
            return "UNKNOWN", "worker observation receipt is unavailable"
        rows = payload.get("resources", []) if isinstance(payload, dict) else []
        row = next(
            (item for item in rows if isinstance(item, dict)
             and item.get("resource_id") == resource_id),
            None,
        )
        if row is None:
            return "UNKNOWN", "no worker observation is recorded"
        identity = self.database.resource_observation_identity(resource_id)
        if identity is None or row.get("resource_identity") != identity:
            return "UNKNOWN", "worker observation identity does not match current TPU"
        observed_at = row.get("observed_at")
        if not isinstance(observed_at, (int, float)) or time.time() - observed_at > 120:
            return "UNKNOWN", "worker observation is stale"
        workers = row.get("workers")
        expected = row.get("workers_expected")
        if (not isinstance(workers, list) or not isinstance(expected, int)
                or expected <= 0 or len(workers) != expected
                or {item.get("index") for item in workers if isinstance(item, dict)}
                != set(range(expected))):
            return "UNKNOWN", "worker observation is incomplete"
        if row.get("error") or any(item.get("error") for item in workers):
            return "UNKNOWN", "worker observation reported an error"
        if any(item.get("processes") or item.get("device_pids") for item in workers):
            return "ACTIVE", "worker processes or TPU device owners were observed"
        if all(item.get("device_idle") is True for item in workers):
            return "IDLE", "all workers reported idle devices and no processes"
        return "UNKNOWN", "worker/device idleness was not positively established"

    def _adopt_startup_resources(self) -> tuple[list[str], list[str]]:
        """Partition slots without deleting any existing cloud resource."""
        normal: list[str] = []
        adopted: list[str] = []
        for resource in self.database.resources(self.config.name):
            vm, request = self.cloud.resource_states(resource["tpu_name"])
            adopted.append(resource["id"])
            activity, reason = self._adopted_activity(resource["id"])
            self.logger.info(
                "adopted existing slot %s cloud=%s/%s activity=%s: %s",
                resource["id"],
                vm,
                request,
                activity,
                reason,
            )
        return normal, adopted

    def _monitor_adopted_slot(self, resource_id: str) -> None:
        """Monitor a preserved slot without changing its ownership or lifecycle."""
        previous = None
        while not self.stop_event.is_set():
            resource = self.database.resource(resource_id)
            try:
                lister = getattr(self.cloud, "listed_resource_states", None)
                vm, request = (
                    lister(resource["tpu_name"], self.database.root / "zone-listings",
                           max_age=self.cloud._ZONE_LISTING_MAX_AGE)
                    if lister else self.cloud.resource_states(resource["tpu_name"])
                )
                activity, reason = self._adopted_activity(resource_id)
                current = (vm, request, activity, reason)
                if current != previous:
                    self.logger.info(
                        "adopted slot %s cloud=%s/%s activity=%s: %s",
                        resource_id, vm, request, activity, reason,
                    )
                    previous = current
            except (CloudError, OSError, ValueError) as exc:
                current = ("ERROR", type(exc).__name__, str(exc))
                if current != previous:
                    self.logger.warning(
                        "adopted slot %s monitoring failed closed: %s",
                        resource_id, exc,
                    )
                    previous = current
            if self.stop_event.wait(30):
                return

    def _slot_worker(self, resource_id: str) -> None:
        """Keep storage outages from silently killing a capacity worker.

        An interrupted active attempt is ambiguous: retain its ownership and
        wait for explicit recovery rather than rerunning or deleting its TPU.
        """
        while not self.stop_event.is_set():
            try:
                self._slot(resource_id)
                return
            except (OSError, sqlite3.OperationalError) as exc:
                full = (isinstance(exc, OSError) and exc.errno in {errno.ENOSPC, errno.EDQUOT}) or (
                    isinstance(exc, sqlite3.OperationalError) and "full" in str(exc).lower()
                )
                if not full:
                    raise
                self.logger.error("slot %s paused after local storage exhaustion: %s", resource_id, exc)
            while not self.stop_event.wait(30):
                try:
                    active = any(
                        job["current_resource"] == resource_id
                        and job["status"] in {"RUNNING", "PREPARING", "PROVISIONING"}
                        for job in self.database.jobs(queue_name=self.config.name)
                    )
                    if not active:
                        break
                except (OSError, sqlite3.OperationalError):
                    continue

    def run(self) -> int:
        self.database.ensure_resources(
            self.config.name,
            self.config.capacity,
            user=self.config.remote.user,
            resource_index_start=self.config.resource_index_start,
            resource_name_prefix=self.config.resource_name_prefix,
        )
        self.database.mark_queue(self.config.name, "STARTING", pid=os.getpid())
        try:
            if self.adopt_existing:
                normal_resource_ids, adopted_resource_ids = self._adopt_startup_resources()
            else:
                self.database.clear_capacity_requests(self.config.name)
                recovered = self.database.recover_active_jobs(self.config.name)
                resources_to_reset = {
                    row["current_resource"] for row in recovered if row["current_resource"]
                }
                resources_to_reset.update(
                    row["id"] for row in self.database.resources(self.config.name)
                    if row["status"] != "ABSENT"
                )
                interrupted_resources = {
                    row["current_resource"] for row in recovered if row["current_resource"]
                }
                for resource_id in resources_to_reset:
                    resource = self.database.resource(resource_id)
                    if (resource_id not in interrupted_resources
                            and self._resume_pending_capacity(resource)):
                        continue
                    self._delete_resource(resource_id, resource["tpu_name"])
                if self.fatal_error:
                    self.database.mark_queue(
                        self.config.name, "ERROR", error=self.fatal_error
                    )
                    return 1
                normal_resource_ids = [
                    row["id"] for row in self.database.resources(self.config.name)
                ]
                adopted_resource_ids = []

            self.database.mark_queue(self.config.name, "RUNNING", pid=os.getpid())
            resources = {
                row["id"]: row for row in self.database.resources(self.config.name)
            }
            threads = [
                threading.Thread(
                    target=self._slot_worker,
                    args=(resource_id,),
                    name=f"slot-{resources[resource_id]['slot']}",
                )
                for resource_id in normal_resource_ids
            ]
            threads.extend(
                threading.Thread(
                    target=self._monitor_adopted_slot,
                    args=(resource_id,),
                    name=f"adopted-slot-{resources[resource_id]['slot']}",
                )
                for resource_id in adopted_resource_ids
            )
            for thread in threads:
                thread.start()
            while any(thread.is_alive() for thread in threads):
                if self.fatal_error:
                    break
                time.sleep(1)
            self.stop_event.set()
            for thread in threads:
                thread.join()
            if self.fatal_error:
                for resource_id in normal_resource_ids:
                    resource = self.database.resource(resource_id)
                    self._delete_resource(resource["id"], resource["tpu_name"])
                self.database.mark_queue(self.config.name, "ERROR", error=self.fatal_error)
                return 1
            self.database.mark_queue(self.config.name, "STOPPED")
            return 0
        except Exception as exc:
            self.logger.exception("queue supervisor failed")
            self.database.mark_queue(self.config.name, "ERROR", error=str(exc))
            return 1


def run_supervisor(queue_path: str, *, adopt_existing: bool = False) -> int:
    supervisor = QueueSupervisor(
        load_queue(queue_path), adopt_existing=adopt_existing
    )

    def stop(_signum, _frame):
        supervisor.stop_event.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return supervisor.run()
