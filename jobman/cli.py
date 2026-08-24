from __future__ import annotations

from collections import Counter
import json
import shutil
import subprocess
from pathlib import Path

import click

from jobman.database import Database
from jobman.service import latest_log_paths, start_queue, stop_queue, submit as submit_jobs


CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"]}


_STATUS_COLORS = {
    "RUNNING": "green",
    "SUCCEEDED": "green",
    "READY": "green",
    "PROVISIONING": "cyan",
    "PREPARING": "cyan",
    "QUEUED": "blue",
    "WAITING": "blue",
    "RETRY_WAIT": "yellow",
    "FAILED": "red",
    "BLOCKED": "red",
    "CANCELLED": "red",
    "ERROR": "red",
    "STOPPING": "yellow",
    "STOPPED": "yellow",
    "ABSENT": "bright_black",
}


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return singular if count == 1 else (plural or f"{singular}s")


def _terminal_width() -> int:
    stream = click.get_text_stream("stdout")
    if not getattr(stream, "isatty", lambda: False)():
        return 120
    return max(72, shutil.get_terminal_size(fallback=(120, 24)).columns)


def _truncate(value: str, width: int) -> str:
    if len(value) <= width:
        return value
    if width <= 1:
        return value[:width]
    return value[: width - 1] + "…"


def _echo_table(
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
    *,
    flexible: tuple[int, ...] = (),
    minimums: tuple[int, ...] | None = None,
    right_aligned: tuple[int, ...] = (),
    status_columns: tuple[int, ...] = (),
) -> None:
    if not rows:
        return
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    minimums = minimums or tuple(len(header) for header in headers)
    available = _terminal_width()
    separators = 2 * (len(headers) - 1)
    while sum(widths) + separators > available:
        candidates = [index for index in flexible if widths[index] > minimums[index]]
        if not candidates:
            break
        widths[candidates[0]] -= 1

    def format_cell(value: str, index: int) -> str:
        value = _truncate(value, widths[index])
        if index in right_aligned:
            return value.rjust(widths[index])
        return value.ljust(widths[index])

    heading = "  ".join(format_cell(header, index) for index, header in enumerate(headers))
    rule = "  ".join("─" * width for width in widths)
    click.echo(click.style(heading.rstrip(), bold=True))
    click.echo(click.style(rule.rstrip(), dim=True))
    for row in rows:
        cells = []
        for index, value in enumerate(row):
            cell = format_cell(value, index)
            if index in status_columns:
                state = value.split("(", 1)[0]
                color = _STATUS_COLORS.get(state)
                if color:
                    cell = click.style(cell, fg=color, bold=state == "RUNNING")
            cells.append(cell)
        click.echo("  ".join(cells).rstrip())


def _state_summary(rows: list, key: str = "status") -> str:
    counts = Counter(row[key] for row in rows)
    order = (
        "RUNNING",
        "PREPARING",
        "PROVISIONING",
        "READY",
        "QUEUED",
        "WAITING",
        "RETRY_WAIT",
        "SUCCEEDED",
        "FAILED",
        "BLOCKED",
        "CANCELLED",
        "ERROR",
        "ABSENT",
    )
    parts = [f"{counts[state]} {state.lower().replace('_', ' ')}" for state in order if counts[state]]
    parts.extend(
        f"{count} {state.lower().replace('_', ' ')}"
        for state, count in sorted(counts.items())
        if state not in order
    )
    return " · ".join(parts)


def _progress_summary(rows: list) -> str:
    counts = Counter(row["status"] for row in rows)
    correct = counts["SUCCEEDED"]
    running = counts["RUNNING"]
    left = len(rows) - correct - running
    return f"{correct} correct · {running} running · {left} left"


def _group_by_queue(rows: list) -> dict[str, list]:
    grouped: dict[str, list] = {}
    for row in rows:
        grouped.setdefault(row["queue_name"], []).append(row)
    return grouped


def _controller_state(database: Database, row) -> str:
    attempts = database.attempts(row["id"])
    if not attempts or not attempts[-1]["controller_status"]:
        return "-"
    controller = attempts[-1]["controller_status"]
    restarts = attempts[-1]["controller_restarts"] or 0
    if restarts:
        controller += f"(restarts={restarts})"
    return controller


def _queue_details(row) -> str:
    parts = [f"supervisor {row['status'].lower()}"]
    try:
        tpu = json.loads(row["config_json"]).get("tpu", {})
    except (json.JSONDecodeError, TypeError):
        tpu = {}
    if tpu.get("accelerator"):
        parts.insert(0, tpu["accelerator"])
    if tpu.get("zone"):
        parts.insert(1, tpu["zone"])
    if tpu.get("spot") is not None:
        parts.insert(2, "spot" if tpu["spot"] else "on-demand")
    return " · ".join(parts)


@click.group(context_settings=CONTEXT_SETTINGS)
def cli() -> None:
    """Submit and run durable tasks on TPU queues."""


@cli.command()
@click.argument("task_or_manifest", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--queue", "queue_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
def submit(task_or_manifest: Path, queue_path: Path) -> None:
    """Submit a task or manifest to QUEUE."""
    try:
        job_ids = submit_jobs(task_or_manifest, queue_path)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    for job_id in job_ids:
        click.echo(job_id)


@cli.command()
@click.argument("job_id", required=False)
@click.option("--queue", "queue_name", default=None, help="Restrict output to one queue name.")
@click.option("--all", "show_all", is_flag=True, help="Include jobs hidden by clean.")
def status(job_id: str | None, queue_name: str | None, show_all: bool) -> None:
    """Show durable job state."""
    database = Database()
    rows = database.jobs(
        queue_name=queue_name,
        job_id=job_id,
        include_archived=show_all or job_id is not None,
    )
    if job_id and not rows:
        raise click.ClickException(f"job not found: {job_id}")
    if not rows:
        click.echo("No jobs.")
        return
    grouped = _group_by_queue(rows)
    noun = _plural(len(rows), "job")
    queue_noun = _plural(len(grouped), "queue")
    click.echo(
        click.style(
            f"Jobs · {len(rows)} {noun} · {_progress_summary(rows)} · "
            f"{len(grouped)} {queue_noun}",
            bold=True,
        )
    )
    for queue, queue_rows in grouped.items():
        click.echo()
        count = len(queue_rows)
        click.echo(
            click.style(queue, fg="cyan", bold=True)
            + click.style(
                f" · {count} {_plural(count, 'job')} · {_progress_summary(queue_rows)}",
                dim=True,
            )
        )
        click.echo(click.style(f"States · {_state_summary(queue_rows)}", dim=True))
        table_rows = [
            (
                row["id"],
                row["task_name"],
                row["status"],
                str(row["attempt_count"]),
                _controller_state(database, row),
                (row["last_error"] or "-").replace("\n", " "),
            )
            for row in queue_rows
        ]
        _echo_table(
            ("JOB", "TASK", "STATUS", "ATTEMPTS", "CONTROLLER", "LAST ERROR"),
            table_rows,
            flexible=(5, 1, 4, 0),
            minimums=(14, 16, 11, 8, 12, 8),
            right_aligned=(3,),
            status_columns=(2, 4),
        )


@cli.command()
@click.option("--queue", "queue_name", default=None, help="Restrict output to one queue name.")
@click.option(
    "--all",
    "show_all",
    is_flag=True,
    help="Include inactive, errored, and absent resource slots.",
)
def instance(queue_name: str | None, show_all: bool) -> None:
    """List TPU instances and the jobs currently assigned to them."""
    database = Database()
    if queue_name and database.queue(queue_name) is None:
        raise click.ClickException(f"queue not found: {queue_name}")
    rows = database.instances(queue_name=queue_name, include_absent=show_all)
    if not rows:
        click.echo("No active TPU instances.")
        return

    grouped = _group_by_queue(rows)
    label = "resource slots" if show_all else "active"
    click.echo(click.style(f"TPU instances · {len(rows)} {label}", bold=True))
    for queue, queue_rows in grouped.items():
        click.echo()
        queue_row = database.queue(queue)
        detail = f" · {_queue_details(queue_row)}" if queue_row is not None else ""
        click.echo(click.style(queue, fg="cyan", bold=True) + click.style(detail, dim=True))
        table_rows = [
            (
                str(row["slot"]),
                row["tpu_name"],
                row["status"],
                row["job_id"] or "-",
                row["job_status"] or "-",
                str(row["attempt_count"]) if row["job_id"] else "-",
                row["task_name"] or "-",
            )
            for row in queue_rows
        ]
        _echo_table(
            ("SLOT", "INSTANCE", "STATE", "JOB", "JOB STATUS", "ATTEMPT", "TASK"),
            table_rows,
            flexible=(6, 3),
            minimums=(4, 18, 8, 10, 10, 7, 8),
            right_aligned=(0, 5),
            status_columns=(2, 4),
        )


@cli.command()
@click.argument("job_ids", nargs=-1)
@click.option("--all", "all_terminal", is_flag=True, help="Clean all terminal jobs.")
@click.option("--queue", "queue_name", default=None, help="Restrict --all to one queue name.")
def clean(job_ids: tuple[str, ...], all_terminal: bool, queue_name: str | None) -> None:
    """Hide terminal jobs from status while retaining logs and history."""
    if bool(job_ids) == all_terminal:
        raise click.UsageError("provide JOB_IDS or --all (but not both)")
    if queue_name and not all_terminal:
        raise click.UsageError("--queue can only be used with --all")
    try:
        archived = Database().archive_jobs(
            None if all_terminal else list(job_ids), queue_name=queue_name
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Cleaned {len(archived)} terminal job(s); use 'jobman status --all' to view them.")


@cli.command()
@click.argument("job_id")
@click.option("--attempt", type=int, default=None, help="Show a specific attempt number.")
@click.option("--follow", is_flag=True, help="Follow the selected log files.")
def logs(job_id: str, attempt: int | None, follow: bool) -> None:
    """Show per-worker logs for a job attempt."""
    database = Database()
    if not database.jobs(job_id=job_id):
        raise click.ClickException(f"job not found: {job_id}")
    paths = latest_log_paths(database, job_id, attempt)
    if not paths:
        click.echo("No attempt logs yet.")
        return
    if follow:
        raise SystemExit(subprocess.run(["tail", "-f", *map(str, paths)]).returncode)
    for path in paths:
        click.echo(f"==> {path} <==")
        click.echo(path.read_text(errors="replace"), nl=False)


@cli.command()
@click.argument("job_id")
def cancel(job_id: str) -> None:
    """Cancel a queued, waiting, or retrying job."""
    try:
        status = Database().cancel_job(job_id)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"{job_id}: {status}")


@cli.command()
@click.argument("job_id")
def requeue(job_id: str) -> None:
    """Requeue a failed, blocked, or cancelled job with a fresh retry window."""
    database = Database()
    try:
        status = database.requeue_job(job_id)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    job = database.jobs(job_id=job_id)[0]
    click.echo(
        f"{job_id}: {status}; retry window resets on next dispatch and attempt history is preserved"
    )
    queue_row = database.queue(job["queue_name"])
    if queue_row is not None and queue_row["status"] != "RUNNING":
        click.echo(
            f"Warning: queue {job['queue_name']} is {queue_row['status']}; "
            "requeue does not start or repair the queue.",
            err=True,
        )


@cli.group()
def queue() -> None:
    """Manage queue supervisors and capacity."""


@queue.command("start")
@click.argument("queue_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--foreground", is_flag=True, help="Run in the current terminal for debugging.")
def queue_start(queue_path: Path, foreground: bool) -> None:
    try:
        loaded = start_queue(queue_path, foreground=foreground)
    except SystemExit:
        raise
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Queue {loaded.config.name} started.")


@queue.command("status")
@click.argument("queue_name", required=False)
def queue_status(queue_name: str | None) -> None:
    database = Database()
    rows = [database.queue(queue_name)] if queue_name else database.queues()
    rows = [row for row in rows if row is not None]
    if queue_name and not rows:
        raise click.ClickException(f"queue not found: {queue_name}")
    if not rows:
        click.echo("No queues.")
        return
    click.echo("QUEUE  STATUS  PID  ERROR")
    for row in rows:
        click.echo(f"{row['name']}  {row['status']}  {row['supervisor_pid'] or '-'}  {row['error'] or '-'}")


@queue.command("stop")
@click.argument("queue_name")
def queue_stop(queue_name: str) -> None:
    """Drain active work, delete capacity, and stop a queue."""
    try:
        stop_queue(queue_name)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Queue {queue_name} is stopping; running work will drain first.")


@cli.command()
@click.argument("legacy_worker", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("legacy_tasks", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--output", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--retry-for", required=True, help="Required retry duration for migrated tasks, such as 24h.")
def migrate(legacy_worker: Path, legacy_tasks: Path, output: Path, retry_for: str) -> None:
    """Convert legacy YAML into v4 queue/task files without changing legacy state."""
    from jobman.migrate import migrate_legacy

    try:
        report = migrate_legacy(legacy_worker, legacy_tasks, output, retry_for)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(report, indent=2, sort_keys=True))


@cli.command("_supervise", hidden=True)
@click.argument("queue_path", type=click.Path(exists=True, dir_okay=False))
def supervise(queue_path: str) -> None:
    from jobman.supervisor import run_supervisor

    raise SystemExit(run_supervisor(queue_path))


if __name__ == "__main__":
    cli()
