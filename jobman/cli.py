from __future__ import annotations

from collections import Counter
import json
import shutil
import subprocess
import time
from pathlib import Path

import click

from jobman.config import parse_duration
from jobman.database import Database
from jobman.service import (
    latest_log_paths,
    recover_missing_slot,
    relaunch_terminal_slot,
    start_queue,
    stop_queue,
    submit as submit_jobs,
)


CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"]}


_STATUS_COLORS = {
    "ACTIVE": "green",
    "COMPLETED": "green",
    "PAUSED": "yellow",
    "ABANDONED": "bright_black",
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
    "OPEN": "green",
    "CLOSED": "yellow",
    "AVOID": "red",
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


def _count_summary(counts: dict[str, int]) -> str:
    return ",".join(f"{state}={count}" for state, count in sorted(counts.items())) or "-"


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
@click.option(
    "--queue",
    "queue_paths",
    required=True,
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Eligible queue config; repeat to let any compatible queue claim the job.",
)
def submit(task_or_manifest: Path, queue_paths: tuple[Path, ...]) -> None:
    """Submit a task or manifest to one or more compatible queues."""
    try:
        job_ids = submit_jobs(task_or_manifest, queue_paths)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    for job_id in job_ids:
        click.echo(job_id)


@cli.command()
@click.argument("job_id", required=False)
@click.option("--queue", "queue_name", default=None, help="Restrict output to one queue name.")
@click.option("--all", "show_all", is_flag=True, help="Show all native jobs, including history hidden by clean.")
def status(job_id: str | None, queue_name: str | None, show_all: bool) -> None:
    """Show active experiments and capacity, or inspect a native JOB_ID."""
    database = Database()
    if job_id is None and queue_name is None and not show_all:
        from jobman.board import default_registry_path, load_registry, build_snapshot
        from jobman.cli_overview import emit_overview
        registry = load_registry(default_registry_path(database))
        if registry.experiments:
            emit_overview(build_snapshot(database, registry, include_workload_observations=True), _echo_table)
            return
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
                ",".join(database.eligible_queues(row["id"])),
                _controller_state(database, row),
                (row["last_error"] or "-").replace("\n", " "),
            )
            for row in queue_rows
        ]
        _echo_table(
            ("JOB", "TASK", "STATUS", "ATTEMPTS", "ELIGIBLE QUEUES", "CONTROLLER", "LAST ERROR"),
            table_rows,
            flexible=(6, 4, 1, 5, 0),
            minimums=(14, 16, 11, 8, 14, 12, 8),
            right_aligned=(3,),
            status_columns=(2, 5),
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


def _board_context(ctx: click.Context):
    from jobman.board import default_registry_path, load_registry

    database = ctx.obj["database"]
    path = ctx.obj["registry_path"] or default_registry_path(database)
    return database, load_registry(path), path


def _refresh_board(ctx: click.Context, *, live: bool, queue_names: set[str] | None = None):
    from jobman.board import build_snapshot, reconcile

    database, registry, _path = _board_context(ctx)
    if live:
        reconcile(
            database,
            queue_names=queue_names,
            ignored_queue_names=set(registry.ignored_queues),
        )
    return build_snapshot(database, registry, include_workload_observations=True)


def _emit_board_status(ctx: click.Context, *, live: bool, as_json: bool, show_all: bool = False) -> None:
    snapshot = _refresh_board(ctx, live=live)
    if as_json:
        click.echo(json.dumps(snapshot, indent=2, sort_keys=True))
        return
    if not show_all:
        from jobman.cli_overview import emit_overview
        emit_overview(snapshot, _echo_table)
        return
    fleet = snapshot["fleet"]
    states = fleet["jobman_states"]
    state_summary = " · ".join(
        f"{states[state]} {state.lower().replace('_', ' ')}"
        for state in (
            "BUSY", "RUNNING", "PREPARING", "PROVISIONING", "READY",
            "ERROR", "ABSENT",
        )
        if states.get(state)
    )
    click.echo(
        click.style(
            f"TPU Control Board · {fleet['resource_slots']} slots"
            + f" · {fleet.get('observed_active', 0)} workload observed"
            + f" · {fleet['verified_idle']} verified idle"
            + f" · {fleet.get('needs_verification', 0)} need verification",
            bold=True,
        )
    )
    if state_summary:
        click.echo(f"Scheduler records · {state_summary} (reservations, not measured activity)")
    dispatcher = snapshot['dispatcher']
    click.echo(f"Dispatcher · {dispatcher['mode']} · {dispatcher['freshness']}")
    rows = [
        (
            row["experiment_id"],
            row["lifecycle"],
            row["jobman_status"],
            (
                f"{row['cloud_state']} ({row['cloud_freshness']})"
                if row["cloud_state"] else "-"
            ),
            row["workload_freshness"],
            row["queue"] or "-",
        )
        for row in snapshot["experiments"]
    ]
    if rows:
        click.echo()
        _echo_table(
            ("EXPERIMENT", "LIFECYCLE", "JOBMAN", "CLOUD", "WORKLOAD", "PLACEMENT"),
            rows,
            flexible=(0, 5),
            minimums=(16, 10, 11, 14, 10, 14),
            status_columns=(1, 2),
        )
    if snapshot["capacity_request_groups"]:
        click.echo()
        click.echo(click.style("Capacity requests", bold=True))
        for group in snapshot["capacity_request_groups"]:
            click.echo(
                click.style(
                    f"{group['region']} · {group['accelerator_type']} "
                    f"· {group['count']}",
                    bold=True,
                )
            )
            capacity_rows = [
                (
                    row["job_id"], row["status"], row["resource_state"] or "-",
                    (
                        f"{row['cloud_state']} ({row['cloud_freshness']})"
                        if row["cloud_state"] else "-"
                    ),
                    row["queue"],
                    row["experiment_id"] or "-",
                )
                for row in group["requests"]
            ]
            _echo_table(
                ("JOB", "JOBMAN", "RESOURCE", "CLOUD", "QUEUE", "EXPERIMENT"),
                capacity_rows,
                flexible=(4, 5),
                minimums=(22, 12, 10, 16, 18, 12),
                status_columns=(1, 2),
            )
    if snapshot["availability"]:
        click.echo()
        click.echo(click.style("Availability windows · UTC", bold=True))
        _emit_availability_table(snapshot["availability"])
    if snapshot["unclassified_jobs"]:
        click.echo(
            f"\nUnclassified active workloads · {len(snapshot['unclassified_jobs'])}"
        )
    click.echo()
    click.echo(
        f"Attention · {fleet['mismatches']} mismatches · "
        f"{fleet['unknown_cloud_state']} unknown cloud states"
    )
    if snapshot["errors"]:
        for error in snapshot["errors"]:
            click.echo(f"Warning: {error}", err=True)


def _emit_availability_table(rows: list[dict]) -> None:
    _echo_table(
        ("POOL", "RECOMMENDED", "HIST", "NOW", "NEXT", "QUEUES", "CAPACITY", "CLOUD", "ACTION"),
        [
            (
                f"{row['zone']} {row['accelerator_family']}",
                row["recommended_utc_window"],
                (
                    f"{row['historical_probe_success_percent']:g}%"
                    if row["historical_probe_success_percent"] is not None else "-"
                ),
                row["window_state"],
                (row["next_window_start"] or "-").replace(":00Z", "Z"),
                _count_summary(row["queue_states"]),
                _count_summary(row["capacity_request_states"]),
                _count_summary(row["cloud_states"]),
                row["action"],
            )
            for row in rows
        ],
        flexible=(0, 4, 5, 6, 7),
        minimums=(16, 11, 5, 6, 12, 10, 10, 10, 12),
        status_columns=(3,),
    )


@cli.group(invoke_without_command=True)
@click.option(
    "--registry",
    "registry_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Experiment registry YAML; defaults to the Jobman state directory.",
)
@click.option("--all", "show_all", is_flag=True, help="Show historical experiments and scheduler records.")
@click.pass_context
def board(ctx: click.Context, registry_path: Path | None, show_all: bool) -> None:
    """Inspect TPU fleet truth, freshness, mismatches, and safe placement."""
    ctx.obj = {"database": Database(), "registry_path": registry_path, "show_all": show_all}
    if ctx.invoked_subcommand is None:
        _emit_board_status(ctx, live=False, as_json=False, show_all=show_all)


@board.command("status")
@click.option("--live", is_flag=True, help="Refresh exact TPU states before rendering.")
@click.option("--json", "as_json", is_flag=True, help="Emit normalized JSON.")
@click.option("--all", "show_all", is_flag=True, help="Show historical experiments and scheduler records.")
@click.pass_context
def board_status(ctx: click.Context, live: bool, as_json: bool, show_all: bool) -> None:
    """Show experiments and recorded, cloud, and workload state separately."""
    try:
        _emit_board_status(ctx, live=live, as_json=as_json, show_all=show_all or ctx.obj.get("show_all", False))
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


@board.command("capacity")
@click.option("--json", "as_json", is_flag=True, help="Emit current recovery observations as JSON.")
@click.pass_context
def board_capacity(ctx: click.Context, as_json: bool) -> None:
    """Show current requested TPU identities and replacement status."""
    from jobman.cli_overview import capacity_state, age
    snapshot = _refresh_board(ctx, live=False)
    capacity = snapshot.get("capacity_status")
    if as_json:
        click.echo(json.dumps(capacity, indent=2, sort_keys=True))
        return
    if capacity is None or capacity.get('error'):
        click.echo((capacity or {}).get('error') or 'No current capacity recovery feed configured.')
        return
    rows = capacity['requests']
    click.echo(click.style(f"Capacity · {len(rows)} ongoing requests", bold=True))
    _echo_table(('REQUEST', 'REGION / TYPE', 'STATUS', 'CHECKED'), [
        (r['request_name'], f"{r.get('region') or '?'} / {r.get('accelerator') or '?'}",
         capacity_state(r, capacity.get('read_at', snapshot['generated_at'])) + (': ' + r['reason'] if r.get('reason') else ''),
         age(r.get('observed_at'), capacity.get('read_at', snapshot['generated_at']))) for r in rows
    ], flexible=(0, 2), minimums=(28, 20, 16, 10))


@board.command("availability")
@click.option("--live", is_flag=True, help="Refresh exact TPU states before rendering.")
@click.option("--json", "as_json", is_flag=True, help="Emit normalized JSON.")
@click.pass_context
def board_availability(ctx: click.Context, live: bool, as_json: bool) -> None:
    """Track current pool state against historical UTC availability windows."""
    try:
        snapshot = _refresh_board(ctx, live=live)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    rows = snapshot["availability"]
    if as_json:
        click.echo(
            json.dumps(
                {"generated_at": snapshot["generated_at"], "availability": rows},
                indent=2,
                sort_keys=True,
            )
        )
        return
    if not rows:
        click.echo("No availability profiles configured.")
        return
    click.echo(click.style("TPU availability tracker · UTC", bold=True))
    _emit_availability_table(rows)


@board.command("reconcile")
@click.option("--queue", "queue_names", multiple=True, help="Refresh only named queues.")
@click.option("--workers", type=click.IntRange(1, 32), default=8, show_default=True)
@click.option("--json", "as_json", is_flag=True, help="Emit observations as JSON.")
@click.pass_context
def board_reconcile(
    ctx: click.Context,
    queue_names: tuple[str, ...],
    workers: int,
    as_json: bool,
) -> None:
    """Refresh exact TPU VM and queued-resource states; never accesses GCS."""
    from jobman.board import reconcile

    database, registry, _path = _board_context(ctx)
    known = {row["name"] for row in database.queues()}
    missing = sorted(set(queue_names) - known)
    if missing:
        raise click.ClickException(f"queue not found: {', '.join(missing)}")
    observations = reconcile(
        database,
        queue_names=set(queue_names) or None,
        ignored_queue_names=set(registry.ignored_queues),
        max_workers=workers,
    )
    if as_json:
        click.echo(json.dumps(observations, indent=2, sort_keys=True))
    else:
        click.echo(
            f"Reconciled {len(observations)} resource slots · "
            "GCS operations: 0 Class A, 0 Class B"
        )


@board.command("idle")
@click.option("--live", is_flag=True, help="Refresh exact TPU states first.")
@click.option("--json", "as_json", is_flag=True, help="Emit normalized JSON.")
@click.pass_context
def board_idle(ctx: click.Context, live: bool, as_json: bool) -> None:
    """List only freshly verified idle TPU resources."""
    try:
        snapshot = _refresh_board(ctx, live=live)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    rows = [row for row in snapshot["resources"] if row["verified_idle"]]
    if as_json:
        click.echo(json.dumps(rows, indent=2, sort_keys=True))
        return
    if not rows:
        click.echo("No verified idle TPU resources.")
        return
    _echo_table(
        ("RESOURCE", "TPU", "QUEUE", "VM", "QUEUED RESOURCE"),
        [
            (
                row["resource_id"], row["tpu_name"], row["queue"],
                row["vm_state"], row["queued_resource_state"],
            )
            for row in rows
        ],
        flexible=(1, 2),
        minimums=(12, 18, 14, 6, 15),
    )


@board.command("mismatches")
@click.option("--live", is_flag=True, help="Refresh exact TPU states first.")
@click.option("--json", "as_json", is_flag=True, help="Emit normalized JSON.")
@click.pass_context
def board_mismatches(ctx: click.Context, live: bool, as_json: bool) -> None:
    """Show fresh disagreements between Jobman and Cloud TPU."""
    try:
        snapshot = _refresh_board(ctx, live=live)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    rows = [row for row in snapshot["resources"] if row["mismatch"]]
    if as_json:
        click.echo(json.dumps(rows, indent=2, sort_keys=True))
        return
    if not rows:
        click.echo("No fresh Jobman/cloud mismatches.")
        return
    _echo_table(
        ("RESOURCE", "JOBMAN", "VM", "QUEUED RESOURCE", "MISMATCH"),
        [
            (
                row["resource_id"], row["jobman_state"], row["vm_state"],
                row["queued_resource_state"], row["mismatch"],
            )
            for row in rows
        ],
        flexible=(0, 4),
        minimums=(12, 9, 8, 15, 20),
        status_columns=(1,),
    )


@board.command("where")
@click.argument("experiment_id")
@click.option("--live", is_flag=True, help="Refresh exact TPU states first.")
@click.option("--json", "as_json", is_flag=True, help="Emit normalized JSON.")
@click.pass_context
def board_where(
    ctx: click.Context,
    experiment_id: str,
    live: bool,
    as_json: bool,
) -> None:
    """Locate one registered experiment and its current Jobman placement."""
    try:
        snapshot = _refresh_board(ctx, live=live)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    matches = [
        row for row in snapshot["experiments"]
        if row["experiment_id"] == experiment_id
    ]
    if not matches:
        raise click.ClickException(f"experiment not found: {experiment_id}")
    row = matches[0]
    if as_json:
        click.echo(json.dumps(row, indent=2, sort_keys=True))
        return
    for key in (
        "experiment_id", "title", "lifecycle", "completed_at", "job_id",
        "jobman_status", "execution_mode", "external_run_id", "queue",
        "resource_id", "cloud_state", "cloud_freshness", "workload_freshness",
        "phase", "progress", "note",
    ):
        click.echo(f"{key}: {row[key] if row[key] is not None else '-'}")
    click.echo(f"dispatcher: {row['dispatcher']['mode']} ({row['dispatcher']['freshness']})")
    for resource in row['assigned_resources']:
        click.echo(
            f"autostart {resource['resource_id']} ({resource['tpu_name']}): "
            f"{resource['autostart_state']} ({resource['autostart_freshness']}) "
            f"— {resource['autostart_reason']}"
        )


@board.group("experiment")
def board_experiment() -> None:
    """Manage local experiment lifecycle and Jobman job associations."""


def _require_experiment(ctx: click.Context, experiment_id: str):
    database, registry, _path = _board_context(ctx)
    registry.experiment(experiment_id)
    return database


@board_experiment.command("complete")
@click.argument("experiment_id")
@click.option("--note", default=None, help="Optional local completion note.")
@click.pass_context
def board_experiment_complete(
    ctx: click.Context, experiment_id: str, note: str | None
) -> None:
    """Mark an experiment complete without changing any jobs or capacity."""
    try:
        database = _require_experiment(ctx, experiment_id)
        database.set_experiment_lifecycle(experiment_id, "COMPLETED", note=note)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Experiment {experiment_id} marked COMPLETED.")
    click.echo("No Jobman job, queue, or TPU resource was changed.")


@board_experiment.command("reopen")
@click.argument("experiment_id")
@click.option("--note", default=None, help="Optional local note.")
@click.pass_context
def board_experiment_reopen(
    ctx: click.Context, experiment_id: str, note: str | None
) -> None:
    """Return a completed or paused experiment to active tracking."""
    try:
        database = _require_experiment(ctx, experiment_id)
        database.set_experiment_lifecycle(experiment_id, "ACTIVE", note=note)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Experiment {experiment_id} marked ACTIVE.")


@board_experiment.command("set-lifecycle")
@click.argument("experiment_id")
@click.argument(
    "lifecycle",
    type=click.Choice(
        ["ACTIVE", "PAUSED", "COMPLETED", "ABANDONED"], case_sensitive=False
    ),
)
@click.option("--note", default=None, help="Optional local lifecycle note.")
@click.pass_context
def board_experiment_set_lifecycle(
    ctx: click.Context, experiment_id: str, lifecycle: str, note: str | None
) -> None:
    """Set local lifecycle state without mutating Jobman or Cloud TPU."""
    try:
        database = _require_experiment(ctx, experiment_id)
        database.set_experiment_lifecycle(experiment_id, lifecycle.upper(), note=note)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Experiment {experiment_id} marked {lifecycle.upper()}.")
    click.echo("No Jobman job, queue, or TPU resource was changed.")


@board_experiment.command("attach-job")
@click.argument("experiment_id")
@click.argument("job_id")
@click.option(
    "--role",
    type=click.Choice(["workload", "capacity-request", "finalizer"]),
    default="workload",
    show_default=True,
)
@click.pass_context
def board_experiment_attach_job(
    ctx: click.Context, experiment_id: str, job_id: str, role: str
) -> None:
    """Associate an existing job with an experiment; never changes the job."""
    normalized_role = role.replace("-", "_").upper()
    try:
        database = _require_experiment(ctx, experiment_id)
        database.attach_experiment_job(experiment_id, job_id, normalized_role)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Attached {job_id} to {experiment_id} as {normalized_role}.")


@board_experiment.command("detach-job")
@click.argument("experiment_id")
@click.argument("job_id")
@click.pass_context
def board_experiment_detach_job(
    ctx: click.Context, experiment_id: str, job_id: str
) -> None:
    """Detach a tracking association without changing the Jobman job."""
    try:
        database = _require_experiment(ctx, experiment_id)
        changed = database.detach_experiment_job(experiment_id, job_id)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    if not changed:
        raise click.ClickException("active experiment/job association not found")
    click.echo(f"Detached {job_id} from {experiment_id}.")


@board.command("heartbeat")
@click.argument("experiment_id")
@click.option("--job", "job_id", default=None, help="Associated Jobman job ID.")
@click.option("--phase", required=True, help="Current workload phase.")
@click.option("--completed", "completed_units", type=click.IntRange(min=0), default=None)
@click.option("--total", "total_units", type=click.IntRange(min=0), default=None)
@click.option("--detail", default=None, help="Optional concise progress detail.")
@click.pass_context
def board_heartbeat(
    ctx: click.Context,
    experiment_id: str,
    job_id: str | None,
    phase: str,
    completed_units: int | None,
    total_units: int | None,
    detail: str | None,
) -> None:
    """Record an explicit local workload heartbeat; never accesses GCS."""
    if (
        completed_units is not None
        and total_units is not None
        and completed_units > total_units
    ):
        raise click.ClickException("--completed cannot exceed --total")
    try:
        database = _require_experiment(ctx, experiment_id)
        database.record_workload_heartbeat(
            experiment_id,
            job_id=job_id,
            phase=phase,
            completed_units=completed_units,
            total_units=total_units,
            detail=detail,
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Heartbeat recorded for {experiment_id}.")


@board.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", type=click.IntRange(1, 65535), default=8787, show_default=True)
@click.pass_context
def board_serve(ctx: click.Context, host: str, port: int) -> None:
    """Serve a cached, read-only local control-board dashboard."""
    from jobman.board_server import serve

    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise click.ClickException("board server may only bind to a loopback address")
    database, _registry, path = _board_context(ctx)
    serve(database, path, host=host, port=port)


@board.command("recommend")
@click.argument("experiment_id")
@click.option("--json", "as_json", is_flag=True, help="Emit normalized JSON.")
@click.pass_context
def board_recommend(ctx: click.Context, experiment_id: str, as_json: bool) -> None:
    """Recommend verified placement; performs no submission or transfer."""
    from jobman.board import recommend_placements

    database, registry, _path = _board_context(ctx)
    try:
        report = recommend_placements(database, registry, experiment_id)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    if as_json:
        click.echo(json.dumps(report, indent=2, sort_keys=True))
        return
    candidates = report["candidates"]
    if candidates:
        _echo_table(
            ("RANK", "QUEUE", "RESOURCE", "ACCELERATOR", "REGION", "AVAILABILITY"),
            [
                (
                    str(index), row["queue"], row["resource_id"],
                    row["accelerator"], row["region"], row["availability"],
                )
                for index, row in enumerate(candidates, start=1)
            ],
            flexible=(1, 2),
            minimums=(4, 14, 12, 11, 10, 14),
        )
    else:
        click.echo("No verified placement candidates.")
    for rejection in report["rejections"]:
        click.echo(f"Rejected {rejection['queue']}: {rejection['reason']}", err=True)
    operations = report["gcs_operations"]
    click.echo(
        f"GCS operations · {operations['class_a']} Class A · "
        f"{operations['class_b_bucket_metadata_reads']} Class B metadata reads"
    )
    click.echo("No job, TPU, queue, lease, or artifact was changed.")


@cli.group()
def shard() -> None:
    """Track explicit workload shards in controller-local durable state."""


@shard.command("init")
@click.argument("experiment_id")
@click.option("--id", "shard_ids", multiple=True, help="Shard ID; repeat as needed.")
@click.option(
    "--manifest",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Text file containing one shard ID per non-empty line.",
)
def shard_init(
    experiment_id: str,
    shard_ids: tuple[str, ...],
    manifest: Path | None,
) -> None:
    """Register a deterministic shard manifest for EXPERIMENT_ID."""
    if bool(shard_ids) == bool(manifest):
        raise click.UsageError("provide repeated --id values or one --manifest")
    ids = list(shard_ids)
    if manifest is not None:
        ids = [line.strip() for line in manifest.read_text().splitlines() if line.strip()]
    try:
        database = Database()
        inserted = database.register_experiment_shards(experiment_id, ids)
        total = database.experiment_shard_summary(experiment_id)["total"]
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"{experiment_id}: registered {inserted} new shard(s); {total} total")


@shard.command("claim")
@click.argument("experiment_id")
@click.argument("job_id", envvar="JOB_ID")
@click.option("--attempt", type=click.IntRange(min=1), required=True, envvar="ATTEMPT")
@click.option("--id", "shard_id", default=None, help="Claim this shard instead of the next pending one.")
@click.option("--lease", default="10m", show_default=True, help="Claim lease duration.")
def shard_claim(
    experiment_id: str,
    job_id: str,
    attempt: int,
    shard_id: str | None,
    lease: str,
) -> None:
    """Atomically claim one pending shard for a running Jobman attempt."""
    try:
        row = Database().claim_experiment_shard(
            experiment_id,
            job_id=job_id,
            job_attempt_number=attempt,
            lease_seconds=parse_duration(lease),
            shard_id=shard_id,
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    if row is None:
        click.echo(json.dumps({"claimed": False}, sort_keys=True))
        return
    click.echo(
        json.dumps(
            {
                "claimed": True,
                "experiment_id": row["experiment_id"],
                "shard_id": row["shard_id"],
                "claim_token": row["claim_token"],
                "lease_expires_at": row["lease_expires_at"],
                "job_id": row["job_id"],
                "attempt": row["job_attempt_number"],
                "queue": row["queue_name"],
                "tpu_name": row["tpu_name"],
                "region": row["region"],
            },
            sort_keys=True,
        )
    )


@shard.command("heartbeat")
@click.argument("claim_token")
@click.option("--lease", default="10m", show_default=True, help="Renewed lease duration.")
def shard_heartbeat(claim_token: str, lease: str) -> None:
    """Renew an active shard claim."""
    try:
        row = Database().heartbeat_shard_claim(
            claim_token, lease_seconds=parse_duration(lease)
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        json.dumps(
            {
                "claim_token": claim_token,
                "shard_id": row["shard_id"],
                "lease_expires_at": row["lease_expires_at"],
            },
            sort_keys=True,
        )
    )


@shard.command("complete")
@click.argument("claim_token")
@click.option("--output", "output_uri", default=None, help="Deterministic output URI.")
@click.option("--checksum", "output_checksum", default=None, help="Output checksum or digest.")
@click.option("--detail", default=None, help="Optional concise completion detail.")
def shard_complete(
    claim_token: str,
    output_uri: str | None,
    output_checksum: str | None,
    detail: str | None,
) -> None:
    """Idempotently mark a claimed shard successful."""
    try:
        row = Database().complete_shard_claim(
            claim_token,
            output_uri=output_uri,
            output_checksum=output_checksum,
            detail=detail,
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        json.dumps(
            {
                "experiment_id": row["experiment_id"],
                "shard_id": row["shard_id"],
                "outcome": row["outcome"],
                "region": row["region"],
                "tpu_name": row["tpu_name"],
            },
            sort_keys=True,
        )
    )


@shard.command("fail")
@click.argument("claim_token")
@click.option("--detail", required=True, help="Failure detail.")
@click.option(
    "--terminal",
    is_flag=True,
    help="Do not return this shard to the pending pool.",
)
def shard_fail(claim_token: str, detail: str, terminal: bool) -> None:
    """Record a failed claim, retrying the shard by default."""
    try:
        row = Database().fail_shard_claim(
            claim_token, detail=detail, retryable=not terminal
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        json.dumps(
            {
                "experiment_id": row["experiment_id"],
                "shard_id": row["shard_id"],
                "outcome": row["outcome"],
            },
            sort_keys=True,
        )
    )


@shard.command("status")
@click.argument("experiment_id")
@click.option("--json", "as_json", is_flag=True, help="Emit normalized JSON.")
@click.option("--history", is_flag=True, help="Include every claim attempt.")
def shard_status(experiment_id: str, as_json: bool, history: bool) -> None:
    """Show shard state and the Spot instance provenance of completed work."""
    database = Database()
    rows = [dict(row) for row in database.experiment_shards(experiment_id)]
    summary = database.experiment_shard_summary(experiment_id)
    if not rows:
        raise click.ClickException(f"no shards registered for {experiment_id}")
    attempts = (
        [dict(row) for row in database.shard_attempts(experiment_id)]
        if history
        else None
    )
    if attempts is not None:
        from jobman.external import ExternalRuns
        attempts.extend({**row, 'execution_mode': 'external'}
                        for row in ExternalRuns(database).rows(experiment_id))
    if as_json:
        payload = {"experiment_id": experiment_id, "summary": summary, "shards": rows}
        if attempts is not None:
            payload["attempts"] = attempts
        click.echo(json.dumps(payload, indent=2, sort_keys=True))
        return
    click.echo(
        click.style(
            f"Shards · {summary['succeeded']}/{summary['total']} succeeded · "
            f"{summary['claimed']} claimed · {summary['pending']} pending · "
            f"{summary['failed']} failed",
            bold=True,
        )
    )
    now = time.time()
    table_rows = []
    for row in rows:
        status = row["status"]
        if status == "CLAIMED" and (row["lease_expires_at"] is None or row["lease_expires_at"] <= now):
            status = "CLAIMED(expired)"
        table_rows.append(
            (
                row["shard_id"],
                status,
                row["job_id"] or ("external:" + row['external_run_id'][:8] if row.get('external_run_id') else "-"),
                str(row["job_attempt_number"] or "-"),
                row["tpu_name"] or "-",
                row["region"] or "-",
                row["output_uri"] or "-",
            )
        )
    _echo_table(
        ("SHARD", "STATUS", "JOB", "ATTEMPT", "TPU", "REGION", "OUTPUT"),
        table_rows,
        flexible=(6, 4, 2, 0),
        minimums=(8, 10, 12, 7, 14, 10, 8),
        right_aligned=(3,),
        status_columns=(1,),
    )
    if attempts is not None:
        click.echo()
        click.echo(json.dumps(attempts, indent=2, sort_keys=True))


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
    eligible = database.eligible_queues(job_id) or [job["queue_name"]]
    queue_rows = [database.queue(name) for name in eligible]
    stopped = [
        row for row in queue_rows if row is not None and row["status"] != "RUNNING"
    ]
    if len(eligible) == 1 and stopped:
        queue_row = stopped[0]
        click.echo(
            f"Warning: queue {job['queue_name']} is {queue_row['status']}; "
            "requeue does not start or repair the queue.",
            err=True,
        )
    elif stopped:
        details = ", ".join(f"{row['name']}={row['status']}" for row in stopped)
        click.echo(
            f"Warning: these eligible queues cannot currently claim the job: {details}. "
            "Requeue does not start or repair queues.",
            err=True,
        )


@cli.group()
def queue() -> None:
    """Manage queue supervisors and capacity."""


@queue.command("start")
@click.argument("queue_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--foreground", is_flag=True, help="Run in the current terminal for debugging.")
@click.option(
    "--adopt-existing",
    is_flag=True,
    help="Preserve and monitor existing TPU slots instead of resetting them.",
)
@click.option(
    "--reset-existing",
    is_flag=True,
    help="Delete the queue's existing TPU slots and start fresh (refused by default when any exist).",
)
def queue_start(queue_path: Path, foreground: bool, adopt_existing: bool, reset_existing: bool) -> None:
    if adopt_existing and reset_existing:
        raise click.ClickException("--adopt-existing and --reset-existing are mutually exclusive")
    try:
        loaded = start_queue(
            queue_path, foreground=foreground, adopt_existing=adopt_existing, reset_existing=reset_existing
        )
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


@queue.command("recover-slot")
@click.argument("queue_name")
@click.argument("slot", type=click.IntRange(min=0))
def queue_recover_slot(queue_name: str, slot: int) -> None:
    """Release one stale slot whose cloud resources are freshly absent."""
    try:
        tpu_name, jobs = recover_missing_slot(queue_name, slot)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Recovered {queue_name}:{slot} ({tpu_name}).")
    for job_id in jobs:
        click.echo(f"Released {job_id} for retry.")


@queue.command("relaunch-terminal-slot")
@click.argument("queue_name")
@click.argument("slot", type=click.IntRange(min=0))
@click.argument("new_name")
def queue_relaunch_terminal_slot(queue_name: str, slot: int, new_name: str) -> None:
    """Replace a freshly terminal TPU under a new collision-checked name."""
    try:
        old_name, replacement, jobs = relaunch_terminal_slot(queue_name, slot, new_name)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Requested {queue_name}:{slot}: {old_name} -> {replacement}.")
    for job_id in jobs:
        click.echo(f"Released {job_id} for retry.")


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


@cli.group("checkpoint")
def checkpoint_group():
    """Publish and stage public Hugging Face checkpoint manifests."""


@checkpoint_group.command("upload")
@click.argument("source_root", type=click.Path(exists=True, file_okay=False))
@click.argument("manifest_file", type=click.Path(exists=True, dir_okay=False))
def checkpoint_upload(source_root, manifest_file):
    """Publish only manifest-approved public files; print a pinned JSON reference."""
    from jobman.hf_transfer import publish_checkpoint
    try:
        reference = publish_checkpoint(source_root, json.loads(Path(manifest_file).read_text()))
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(reference, indent=2, sort_keys=True))


@checkpoint_group.command("resolve")
@click.argument("selector_file", type=click.Path(exists=True, dir_okay=False))
def checkpoint_resolve(selector_file):
    """Resolve latest full-state checkpoint once; print the pinned reference."""
    from jobman.hf_transfer import resolve_latest_checkpoint
    try:
        reference = resolve_latest_checkpoint(json.loads(Path(selector_file).read_text()))
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(reference, indent=2, sort_keys=True))


@checkpoint_group.command("download")
@click.argument("reference_file", type=click.Path(exists=True, dir_okay=False))
@click.argument("destination", type=click.Path(file_okay=False))
def checkpoint_download(reference_file, destination):
    """Stage exact public artifacts and print the integrity-checked directory."""
    from jobman.hf_transfer import download_checkpoint
    try:
        directory = download_checkpoint(json.loads(Path(reference_file).read_text()), destination)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(str(directory))


@cli.command("_supervise", hidden=True)
@click.argument("queue_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--adopt-existing", is_flag=True)
def supervise(queue_path: str, adopt_existing: bool) -> None:
    from jobman.supervisor import run_supervisor

    raise SystemExit(run_supervisor(queue_path, adopt_existing=adopt_existing))


if __name__ == "__main__":
    cli()
