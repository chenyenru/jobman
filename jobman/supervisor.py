from __future__ import annotations

import json
import logging
import os
import random
import signal
import threading
import time
from pathlib import Path

from jobman.cloud import CloudError, CloudRuntime, PermanentCloudError, ProvisionTimeout
from jobman.config import LoadedQueue, load_queue, parse_duration
from jobman.controller import ControllerWorkload
from jobman.database import Database


class QueueSupervisor:
    def __init__(self, queue: LoadedQueue, database: Database | None = None):
        self.queue = queue
        self.config = queue.config
        self.database = database or Database()
        self.cloud = CloudRuntime(queue)
        self.stop_event = threading.Event()
        self.fatal_error: str | None = None
        log_dir = self.database.root / "queues" / self.config.name
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = log_dir
        self.logger = logging.getLogger(f"jobman.queue.{self.config.name}")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
            file_handler = logging.FileHandler(log_dir / "supervisor.log")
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

    def _delete_resource(self, resource_id: str, name: str) -> bool:
        try:
            self.cloud.delete(name)
        except Exception as exc:
            self.logger.error("could not delete resource %s: %s", name, exc)
            detail = f"could not delete TPU {name}: {exc}"
            self.database.update_resource(resource_id, "ERROR", error=detail)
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
        while not self.stop_event.is_set():
            if self._queue_is_stopping():
                self._delete_resource(resource_id, name)
                return

            self.database.update_dependency_states(self.config.name)
            self.database.expire_retries(self.config.name)
            job = self.database.reserve_job(self.config.name, resource_id, parse_duration)
            if job is None:
                current = self.database.resource(resource_id)
                if current["status"] == "READY":
                    idle_since = current["idle_since"] or time.time()
                    self.database.update_resource(resource_id, "READY", idle_since=idle_since)
                    if time.time() - idle_since >= idle_timeout:
                        self.logger.info("deleting idle TPU %s", name)
                        self._delete_resource(resource_id, name)
                time.sleep(2)
                continue

            job_id = job["id"]
            task = json.loads(job["task_json"])
            attempt_started = False
            try:
                resource = self.database.resource(resource_id)
                if resource["status"] != "READY":
                    self.database.update_resource(resource_id, "PROVISIONING")
                    self.logger.info("provisioning TPU %s for job %s", name, job_id)
                    self.cloud.ensure_ready(
                        name, deadline=job["retry_deadline"], should_stop=self._queue_is_stopping
                    )
                    self.database.mark_job_preparing(job_id)
                    self.database.update_resource(resource_id, "PREPARING")
                    self.logger.info("preparing TPU %s for job %s", name, job_id)
                    self.cloud.prepare(name, self.log_dir / "resources" / resource_id.replace(":", "-"))
                    self.database.update_resource(resource_id, "READY")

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
            except ProvisionTimeout as exc:
                self.database.requeue_reserved_job(job_id, str(exc), self._backoff(job["attempt_count"]))
                self._delete_resource(resource_id, name)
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

    def run(self) -> int:
        self.database.ensure_resources(
            self.config.name,
            self.config.capacity,
            user=self.config.remote.user,
            resource_index_start=self.config.resource_index_start,
        )
        self.database.mark_queue(self.config.name, "STARTING", pid=os.getpid())
        try:
            self.cloud.validate_bucket_region()
            recovered = self.database.recover_active_jobs(self.config.name)
            resources_to_reset = {row["current_resource"] for row in recovered if row["current_resource"]}
            resources_to_reset.update(
                row["id"] for row in self.database.resources(self.config.name) if row["status"] != "ABSENT"
            )
            for resource_id in resources_to_reset:
                resource = self.database.resource(resource_id)
                self._delete_resource(resource_id, resource["tpu_name"])
            if self.fatal_error:
                self.database.mark_queue(self.config.name, "ERROR", error=self.fatal_error)
                return 1

            self.database.mark_queue(self.config.name, "RUNNING", pid=os.getpid())
            threads = [
                threading.Thread(target=self._slot, args=(row["id"],), name=f"slot-{row['slot']}")
                for row in self.database.resources(self.config.name)
            ]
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
                for resource in self.database.resources(self.config.name):
                    self._delete_resource(resource["id"], resource["tpu_name"])
                self.database.mark_queue(self.config.name, "ERROR", error=self.fatal_error)
                return 1
            self.database.mark_queue(self.config.name, "STOPPED")
            return 0
        except Exception as exc:
            self.logger.exception("queue supervisor failed")
            self.database.mark_queue(self.config.name, "ERROR", error=str(exc))
            return 1


def run_supervisor(queue_path: str) -> int:
    supervisor = QueueSupervisor(load_queue(queue_path))

    def stop(_signum, _frame):
        supervisor.stop_event.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return supervisor.run()
