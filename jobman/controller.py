from __future__ import annotations

import logging
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

from jobman.config import parse_duration
from jobman.database import Database


class ControllerWorkload:
    """Supervise one task-defined workload on the Jobman controller host."""

    def __init__(
        self,
        *,
        database: Database,
        job_id: str,
        attempt: int,
        task: dict,
        snapshot_dir: Path,
        log_dir: Path,
        environment: dict[str, str],
        stop_event: threading.Event,
        logger: logging.Logger,
        poll_interval: float = 1.0,
        terminate_timeout: float = 10.0,
    ):
        self.database = database
        self.job_id = job_id
        self.attempt = attempt
        self.task = task
        self.snapshot_dir = Path(snapshot_dir)
        self.log_dir = Path(log_dir)
        self.environment = environment
        self.stop_event = stop_event
        self.logger = logger
        self.poll_interval = poll_interval
        self.terminate_timeout = terminate_timeout

    @property
    def config(self) -> dict:
        controller = self.task.get("controller")
        if not controller:
            raise ValueError(f"task {self.job_id} has no controller workload")
        return controller

    @property
    def log_path(self) -> Path:
        return self.log_dir / "controller.log"

    def _record(
        self,
        status: str,
        *,
        pid: int | None,
        restarts: int,
        exit_code: int | None = None,
        error: str | None = None,
    ) -> None:
        self.database.update_controller(
            self.job_id,
            self.attempt,
            status=status,
            pid=pid,
            restarts=restarts,
            exit_code=exit_code,
            error=error,
        )

    @staticmethod
    def _terminate(process: subprocess.Popen, timeout: float) -> int:
        if process.poll() is not None:
            return process.returncode
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return process.wait()
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return process.wait()

    def _should_restart(self, returncode: int | None, restarts: int) -> bool:
        policy = self.config["restart"]
        requested = policy == "always" or (
            policy == "on-failure" and returncode != 0
        )
        maximum = self.config.get("max_restarts")
        return requested and (maximum is None or restarts < maximum)

    def run(self) -> None:
        config = self.config
        delay = parse_duration(config["restart_delay"])
        command = [
            "bash",
            str(self.snapshot_dir / "controller.sh"),
            *[str(value) for value in config.get("args", [])],
        ]
        self.log_dir.mkdir(parents=True, exist_ok=True)
        restarts = 0

        while not self.stop_event.is_set():
            process: subprocess.Popen | None = None
            returncode: int | None = None
            error: str | None = None
            with self.log_path.open("a", buffering=1) as output:
                output.write(
                    f"[jobman-controller] start attempt={self.attempt} "
                    f"restart={restarts} command={command!r}\n"
                )
                try:
                    process = subprocess.Popen(
                        command,
                        cwd=self.snapshot_dir,
                        env=self.environment,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        text=True,
                    )
                    self._record("RUNNING", pid=process.pid, restarts=restarts)
                    self.logger.info(
                        "controller workload for %s attempt %s started as pid %s",
                        self.job_id,
                        self.attempt,
                        process.pid,
                    )
                    while process.poll() is None and not self.stop_event.wait(
                        self.poll_interval
                    ):
                        pass
                    if self.stop_event.is_set():
                        returncode = self._terminate(process, self.terminate_timeout)
                        error = "remote task ended; controller workload stopped"
                        output.write(
                            f"[jobman-controller] stopped returncode={returncode}\n"
                        )
                        self._record(
                            "STOPPED",
                            pid=None,
                            restarts=restarts,
                            exit_code=returncode,
                            error=error,
                        )
                        return
                    returncode = process.returncode
                except Exception as exc:
                    error = f"could not launch controller workload: {exc}"
                    output.write(f"[jobman-controller] {error}\n")

                if error is None and returncode != 0:
                    error = f"controller workload exited with code {returncode}"
                output.write(
                    f"[jobman-controller] exit returncode={returncode} "
                    f"restart={restarts}\n"
                )

            if not self._should_restart(returncode, restarts):
                status = "SUCCEEDED" if returncode == 0 else "FAILED"
                self._record(
                    status,
                    pid=None,
                    restarts=restarts,
                    exit_code=returncode,
                    error=error,
                )
                self.logger.info(
                    "controller workload for %s attempt %s finished: %s",
                    self.job_id,
                    self.attempt,
                    status,
                )
                return

            self._record(
                "RESTART_WAIT",
                pid=None,
                restarts=restarts,
                exit_code=returncode,
                error=error,
            )
            self.logger.warning(
                "controller workload for %s attempt %s will restart in %ss: %s",
                self.job_id,
                self.attempt,
                delay,
                error or f"exit {returncode}",
            )
            if self.stop_event.wait(delay):
                self._record(
                    "STOPPED",
                    pid=None,
                    restarts=restarts,
                    exit_code=returncode,
                    error="remote task ended during controller restart wait",
                )
                return
            restarts += 1
