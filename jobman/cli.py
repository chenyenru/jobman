# jobman/cli.py
import atexit
import json
import os
import re
import shutil
import click
import subprocess
import textwrap
import time
from pathlib import Path
from omegaconf import OmegaConf

from jobman.jobman import JobMan

from jobman.utils import setup_logger

CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"]}


def _terminal_width():
    return max(40, shutil.get_terminal_size(fallback=(120, 24)).columns)


def _wrap_output_line(text, width=None, subsequent_indent="  "):
    return textwrap.fill(
        text,
        width=width or _terminal_width(),
        subsequent_indent=subsequent_indent,
        break_long_words=True,
        break_on_hyphens=False,
    )


def _format_responsive_table(rows, headers, width=None):
    """Render queue rows without overflowing narrow terminals."""
    from tabulate import tabulate

    if not rows:
        return ""
    width = width or _terminal_width()
    records = [dict(zip(headers, row)) for row in rows]

    if width >= 132:
        return tabulate(rows, headers=headers, tablefmt="simple", disable_numparse=True)

    if width >= 88:
        preferred = ["Task ID", "Status"]
        if any(record.get("Running Jobs", "-") != "-" for record in records):
            preferred.append("Running Jobs")
        preferred.append("Shard Progress" if "Shard Progress" in headers else "Total Shards")
        preferred.extend(header for header in ("Shards Left", "Runs", "Fails") if header in headers)
        compact_headers = {
            "Task ID": "Task",
            "Running Jobs": "Jobs",
            "Total Shards": "Shards",
            "Shard Progress": "Progress",
            "Shards Left": "Left",
        }
        compact_rows = [[record.get(header, "-") for header in preferred] for record in records]
        fixed_width = sum(max(len(compact_headers.get(header, header)), 8) + 2 for header in preferred[1:])
        task_width = max(24, width - fixed_width)
        max_widths = [task_width] + [18 if header == "Running Jobs" else 15 if header == "Status" else 12 for header in preferred[1:]]
        return tabulate(
            compact_rows,
            headers=[compact_headers.get(header, header) for header in preferred],
            tablefmt="simple",
            disable_numparse=True,
            maxcolwidths=max_widths,
            break_long_words=True,
            break_on_hyphens=False,
        )

    lines = []
    for record in records:
        status = str(record.get("Status", "?"))
        task_width = max(12, width - len(status) - 3)
        task_lines = textwrap.wrap(
            str(record.get("Task ID", "?")),
            width=task_width,
            break_long_words=True,
            break_on_hyphens=False,
        ) or ["?"]
        lines.append(f"[{status}] {task_lines[0]}")
        lines.extend(f"  {part}" for part in task_lines[1:])
        details = []
        for header in ("Running Jobs", "Shard Progress", "Total Shards", "Shards Left", "Runs", "Fails"):
            value = record.get(header)
            if value not in (None, "", "-"):
                label = {
                    "Running Jobs": "jobs",
                    "Shard Progress": "progress",
                    "Total Shards": "shards",
                    "Shards Left": "left",
                }.get(header, header.lower())
                details.append(f"{label} {value}")
        if details:
            detail_text = " | ".join(details)
            lines.extend(
                f"  {part}"
                for part in textwrap.wrap(
                    detail_text,
                    width=max(20, width - 2),
                    break_long_words=True,
                    break_on_hyphens=False,
                )
            )
    return "\n".join(lines)


def _format_worker_summary(groups, width=None):
    width = width or _terminal_width()
    counts = " | ".join(f"{label} {len(ids)}" for label, ids in groups if ids or label in ("working", "idle"))
    lines = [f"Workers: {counts}"]
    for label, ids in groups:
        if ids:
            lines.extend(
                textwrap.wrap(
                    f"  {label}: {' '.join(ids)}",
                    width=width,
                    subsequent_indent="    ",
                    break_long_words=False,
                    break_on_hyphens=False,
                )
            )
    return "\n".join(lines)


class HelpAliasesGroup(click.Group):
    """Click group that gives every subcommand both -h and --help."""

    def command(self, *args, **kwargs):
        kwargs.setdefault("context_settings", CONTEXT_SETTINGS)
        return super().command(*args, **kwargs)

    def group(self, *args, **kwargs):
        kwargs.setdefault("context_settings", CONTEXT_SETTINGS)
        kwargs.setdefault("cls", HelpAliasesGroup)
        return super().group(*args, **kwargs)


def _tail_text(path, lines=80):
    path = Path(path)
    if not path.exists():
        return ""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        end = f.tell()
        block_size = 8192
        blocks = []
        line_count = 0
        while end > 0 and line_count <= lines:
            read_size = min(block_size, end)
            end -= read_size
            f.seek(end)
            block = f.read(read_size)
            blocks.append(block)
            line_count += block.count(b"\n")
        data = b"".join(reversed(blocks))
    return data.decode("utf-8", errors="replace").splitlines()[-lines:]


def _print_tail(path, lines=80):
    path = Path(path)
    print(f"\n==> {path} <==")
    if not path.exists():
        print("(missing)")
        return
    tail = _tail_text(path, lines)
    if not tail:
        print("(empty)")
        return
    print("\n".join(tail))


def _get_job_meta(job_id):
    jm = JobMan()
    with jm.with_meta_lock() as meta:
        if job_id not in meta:
            raise click.ClickException(f"Job ID not found: {job_id}")
        return jm, meta[job_id]


def _task_log_root(job_dir):
    return Path(job_dir).parent.parent / "tasks"


def _find_task_logs_for_job(job_dir, job_id, worker=None, task=None):
    root = _task_log_root(job_dir)
    if not root.exists():
        return []
    worker_glob = "*" if worker is None else str(worker)
    pattern = f"run_*_job{job_id}_worker_{worker_glob}.log"
    search_roots = [root / task] if task else [root]
    matches = []
    for search_root in search_roots:
        if search_root.exists():
            matches.extend(search_root.rglob(pattern))
    return sorted(matches, key=lambda p: (p.stat().st_mtime, str(p)))


def _find_task_meta_for_job(job_dir, job_id, task=None):
    root = _task_log_root(job_dir)
    if not root.exists():
        return []
    pattern = f"run_*_job{job_id}_meta.yaml"
    search_roots = [root / task] if task else [root]
    matches = []
    for search_root in search_roots:
        if search_root.exists():
            matches.extend(search_root.rglob(pattern))
    return sorted(matches, key=lambda p: (p.stat().st_mtime, str(p)))


def get_cfg(job_id):
    jm = JobMan()  
    user = os.environ.get("USER")
    
    with jm.with_meta_lock() as meta:
        if job_id not in meta:
            raise KeyError(f"Job ID not found: {job_id}")
        
    job_meta = meta[job_id]
    owner = job_meta['user']
    if owner != user:
        raise PermissionError(f"Meta owner mismatch for {job_id}: owner={owner}, current_user={user}")
    
    config_path = job_meta['config_path']
    cfg = OmegaConf.load(config_path)
    
    return cfg
        
@click.group(cls=HelpAliasesGroup, context_settings=CONTEXT_SETTINGS)
def cli():
    """JobMan CLI: manage TPU jobs."""
    pass

@cli.command()
@click.argument('config_path', type=click.Path(exists=True))
def create(config_path):
    jm = JobMan()  
    job_id = jm.create_job(config_path)
    jm.start_job(job_id)
    
@cli.command(name="resume")
@click.argument("job_id", type=str)
def resume(job_id):
    """Cancel a running job."""
    jm = JobMan()
    jm.start_job(job_id)
    
@cli.command(name="stop")
@click.argument("job_ids", type=str, nargs=-1, required=True)
def stop(job_ids):
    """Stop one or more running jobs."""
    from jobman.queue import Queue

    jm = JobMan()

    for job_id in job_ids:
        # Check if this is a queue mode job and release the task
        try:
            cfg = get_cfg(job_id)
            queue_cfg = getattr(cfg.job, 'queue', None)
            if queue_cfg and queue_cfg.get('enabled', False):
                queue_config_path = queue_cfg.get('config')
                if queue_config_path:
                    from pathlib import Path
                    if not Path(queue_config_path).is_absolute():
                        base_dir = Path(cfg.job.dir).parent.parent.parent
                        queue_config_path = base_dir / queue_config_path

                    logger = setup_logger(stdout=False)
                    q = Queue(queue_config_path, logger)
                    task_id = q.find_task_by_job(job_id)
                    if task_id:
                        q.release_task(task_id, job_id, status='interrupted')
                        print(f"Released task '{task_id}' (marked as interrupted)")
        except Exception:
            pass  # If we can't release the task, still stop the job

        jm.stop_job(job_id)
    
@cli.command(name="reboot")
@click.argument("job_ids", type=str, nargs=-1, required=True)
@click.option("--force", is_flag=True, help="Force re-run ALL setup steps (SSH, gcsfuse, venv, prefix)")
@click.option("--force-prefix", is_flag=True, help="Force re-run only the prefix scripts")
def reboot(job_ids, force, force_prefix):
    """Stop and restart one or more jobs."""
    jm = JobMan()
    for job_id in job_ids:
        jm.stop_job(job_id)
        jm.start_job(job_id, force=force, force_prefix=force_prefix)

@cli.command(name="refresh")
@click.argument("job_ids", type=str, nargs=-1, required=True)
@click.option("--force", is_flag=True, help="Force re-run ALL setup steps after refresh")
@click.option("--force-prefix", is_flag=True, help="Force re-run only prefix scripts after refresh")
def refresh(job_ids, force, force_prefix):
    """Restart controller tmux loops without releasing tasks or deleting TPU resources."""
    jm = JobMan()
    for job_id in job_ids:
        jm.refresh_job(job_id, force=force, force_prefix=force_prefix)

@cli.command(name="requeue")
@click.argument("job_id", type=str)
def requeue(job_id):
    """Stop a queue job, mark current task as interrupted, restart to pick new task."""
    from jobman.queue import Queue

    jm = JobMan()
    cfg = get_cfg(job_id)

    # Check if this is a queue mode job
    queue_cfg = getattr(cfg.job, 'queue', None)
    if not queue_cfg or not queue_cfg.get('enabled', False):
        print(f"Job {job_id} is not in queue mode. Use 'jobman reboot' instead.")
        return

    # Get the queue config path
    queue_config_path = queue_cfg.get('config')
    if not queue_config_path:
        print(f"Job {job_id} has no queue config specified.")
        return

    # Resolve path
    from pathlib import Path
    if not Path(queue_config_path).is_absolute():
        base_dir = Path(cfg.job.dir).parent.parent.parent
        queue_config_path = base_dir / queue_config_path

    logger = setup_logger(stdout=True)
    q = Queue(queue_config_path, logger)

    # Find what task this job is running
    task_id = q.find_task_by_job(job_id)
    if task_id:
        print(f"Job {job_id} is running task '{task_id}'")
        q.release_task(task_id, job_id, status='interrupted')
        print(f"Task '{task_id}' marked as interrupted - will be retried")
    else:
        print(f"Job {job_id} is not currently running any task")

    # Stop and restart
    jm.stop_job(job_id)
    jm.start_job(job_id)
    print(f"Job {job_id} restarted - will pick next available task")
    
@cli.command(name="delete")
@click.argument("job_ids", type=str, nargs=-1, required=True)
def delete(job_ids):
    """Delete one or more jobs (stops job and deletes TPU)."""
    jm = JobMan()
    for job_id in job_ids:
        jm.delete_job(job_id)

@cli.command(name="clean")
@click.argument("job_ids", type=str, nargs=-1, required=True)
def clean(job_ids):
    """Clean one or more jobs (deletes job, TPU, and logs)."""
    jm = JobMan()
    for job_id in job_ids:
        jm.clean_job(job_id)

@cli.command(name="list")
def list_jobs():
    """List all jobs and their status."""
    jm = JobMan()
    jm.list_jobs()

@cli.command(name="logs")
@click.argument("job_id", type=str)
@click.option("--worker", default="0", help="Worker index to show, or 'all'. Defaults to 0.")
@click.option("--task", default=None, help="Restrict to one queue task id.")
@click.option("--kind", type=click.Choice(["auto", "task", "job", "queue", "all"]), default="auto",
              help="Which log family to show.")
@click.option("--lines", default=80, show_default=True, help="Number of lines to show from each log.")
def logs(job_id, worker, task, kind, lines):
    """Show logs for a Jobman job, defaulting to queue task worker 0."""
    _, job_meta = _get_job_meta(job_id)
    job_dir = Path(job_meta["job_dir"])
    log_dir = job_dir / "logs"

    if worker == "all":
        worker_filter = None
    else:
        try:
            worker_filter = int(worker)
        except ValueError:
            raise click.ClickException("--worker must be an integer or 'all'")

    shown = False

    if kind in {"auto", "task", "all"}:
        task_logs = _find_task_logs_for_job(job_dir, job_id, worker=worker_filter, task=task)
        if task_logs:
            logs_to_show = task_logs if worker_filter is None else task_logs[-1:]
            for path in logs_to_show:
                _print_tail(path, lines)
            shown = True
            if kind == "auto":
                return
        elif kind == "task":
            print(f"No task worker logs found for job {job_id}.")
            return

    if kind in {"auto", "queue", "all"}:
        queue_logs = []
        if (log_dir / "queue.log").exists():
            queue_logs.append(log_dir / "queue.log")
        queue_worker_glob = "*" if worker_filter is None else str(worker_filter)
        queue_logs.extend(sorted(log_dir.glob(f"queue_worker_{queue_worker_glob}.log")))
        if queue_logs:
            for path in queue_logs:
                _print_tail(path, lines)
            shown = True
            if kind == "auto":
                return
        elif kind == "queue":
            print(f"No queue logs found for job {job_id}.")
            return

    if kind in {"auto", "job", "all"}:
        job_log = log_dir / "job.log"
        _print_tail(job_log, lines)
        shown = True

    if not shown:
        print(f"No logs found for job {job_id}.")


@cli.command(name="why-failed")
@click.argument("job_id", type=str)
@click.option("--lines", default=200, show_default=True, help="Lines to inspect from recent logs.")
def why_failed(job_id, lines):
    """Summarize the likely reason a job failed or stopped."""
    from omegaconf import OmegaConf
    from jobman.job import Job

    jm, job_meta = _get_job_meta(job_id)
    job_dir = Path(job_meta["job_dir"])
    cfg_path = Path(job_meta["config_path"])
    log_dir = job_dir / "logs"
    session_name = job_meta.get("session_name", f"job_{job_id}")
    has_tmux = jm.check_tmux_session(session_name)
    file_status = Job.read_status(job_dir) or "UNKNOWN"

    print(f"Job: {job_id}")
    print(f"Name: {job_meta.get('name') or job_meta.get('job_name', 'unknown')}")
    print(f"Status file: {file_status}")
    print(f"Controller tmux: {'running' if has_tmux else 'not running'}")
    print(f"Job dir: {job_dir}")

    queue_task = None
    cfg = None
    if cfg_path.exists():
        cfg = OmegaConf.load(cfg_path)
        queue_cfg = getattr(cfg.job, "queue", None)
        if queue_cfg and queue_cfg.get("enabled", False):
            queue_config_path = queue_cfg.get("config")
            if queue_config_path:
                queue_config_path = Path(queue_config_path)
                if not queue_config_path.is_absolute():
                    queue_config_path = job_dir.parent.parent.parent / queue_config_path
                try:
                    from jobman.queue import Queue
                    q = Queue(queue_config_path, setup_logger(stdout=False))
                    queue_task = q.find_task_by_job(job_id)
                    if queue_task:
                        print(f"Current queue task: {queue_task}")
                except Exception as e:
                    print(f"Queue lookup: failed ({e})")

    recent_logs = []
    for path in [log_dir / "job.log", log_dir / "queue.log", log_dir / "tpu.log"]:
        if path.exists():
            recent_logs.append(path)
    task_logs = _find_task_logs_for_job(job_dir, job_id)
    if task_logs:
        recent_logs.extend(task_logs[-4:])
    meta_files = _find_task_meta_for_job(job_dir, job_id)
    if meta_files:
        latest_meta = meta_files[-1]
        print(f"Latest task metadata: {latest_meta}")
        try:
            meta = OmegaConf.to_container(OmegaConf.load(latest_meta), resolve=True)
            if meta.get("status"):
                print(f"Latest task metadata status: {meta.get('status')}")
            if meta.get("worker_exit_codes"):
                print(f"Worker exit codes: {meta.get('worker_exit_codes')}")
        except Exception as e:
            print(f"Could not read latest task metadata: {e}")

    log_text = []
    for path in recent_logs:
        log_text.extend(_tail_text(path, lines))
    joined = "\n".join(log_text)
    lower = joined.lower()

    reasons = []
    if file_status == "DISK_FULL" or "no space left on device" in lower or "disk_full" in lower:
        reasons.append("Local disk was full, so Jobman could not safely write state or logs.")
    if "terminal state \"preempted\"" in lower or "terminal state 'preempted'" in lower:
        reasons.append("GCloud says the TPU reached terminal state PREEMPTED; the VM is gone and cannot be reused.")
    if (
        "ssh failed after" in lower
        or "ssh connection failed" in lower
        or "exit code [255]" in lower
        or "return code [255]" in lower
        or "connection closed by remote host" in lower
        or "connection timed out" in lower
    ):
        reasons.append("SSH to the TPU failed repeatedly, which usually means the TPU was preempted or unreachable.")
    if "preempt" in lower:
        reasons.append("Logs mention preemption.")
    if "host key verification failed" in lower:
        reasons.append("SSH host key verification failed; refresh known_hosts/SSH flags or retry with the current strict-checking settings.")
    if "maintenance event" in lower:
        reasons.append("GCloud reported a TPU maintenance event.")
    if "already_exists" in lower or "already exists" in lower:
        reasons.append("A queued resource with this name already existed; newer Jobman should attach/poll instead of treating this as fatal.")
    if "required prefix failed" in lower or "prefix_fail" in lower:
        reasons.append("A required prefix/setup step failed before task execution.")
    if "failed to submit queued resource" in lower:
        reasons.append("Queued-resource creation failed; inspect tpu.log for the GCloud error.")
    if "non-zero exit" in lower or "setup failed" in lower:
        reasons.append("The remote command or setup returned a non-zero exit code.")
    if file_status == "PREFIX_FAIL":
        reasons.append("Job status is PREFIX_FAIL; rerun after fixing setup with `jobman refresh JOB_ID --force-prefix`.")
    if file_status == "PREEMPTED":
        reasons.append("Job status is PREEMPTED; task should be retried unless queue state was manually changed.")

    print("\nLikely reason:")
    if reasons:
        for reason in dict.fromkeys(reasons):
            print(f"- {reason}")
    else:
        print("- No known failure pattern found in recent logs.")

    if recent_logs:
        print("\nLogs inspected:")
        for path in recent_logs:
            print(f"- {path}")
    else:
        print("\nNo recent logs found to inspect.")
    
@cli.command()
@click.option("--project", "project_id", required=True, help="Project containing the BigQuery billing export table.")
@click.option("--dataset", "dataset_id", required=True, help="BigQuery dataset containing the billing export.")
@click.option("--table", "table_id", default=None, help="Billing export table ID.")
@click.option("--billing-account", "billing_account_id", default=None,
              help="Billing account ID; used to infer gcp_billing_export_resource_v1_<ID> if --table is omitted.")
@click.option("--start", "start_iso", required=True, help="Inclusive start timestamp, e.g. 2026-06-01T00:00:00Z.")
@click.option("--end", "end_iso", required=True, help="Exclusive end timestamp, e.g. 2026-06-17T00:00:00Z.")
@click.option("--billing-project", default=None, help="Project to bill the BigQuery query to. Defaults to --project.")
@click.option("--filter-project", "filter_gcp_project_id", default=None,
              help="Only include spend for this consumed GCP project.id.")
@click.option("--output-csv", default=None, help="Write daily category summary CSV.")
@click.option("--raw-output-csv", default=None, help="Write raw categorized rows CSV.")
def billing(project_id, dataset_id, table_id, billing_account_id, start_iso, end_iso,
            billing_project, filter_gcp_project_id, output_csv, raw_output_csv):
    """Run billing report profiler."""
    from jobman.profilers.billing_report import main as run_billing_report
    try:
        run_billing_report(
            project_id=project_id,
            dataset_id=dataset_id,
            table_id=table_id,
            billing_account_id=billing_account_id,
            start_iso=start_iso,
            end_iso=end_iso,
            billing_project=billing_project,
            filter_gcp_project_id=filter_gcp_project_id,
            output_csv=output_csv,
            raw_output_csv=raw_output_csv,
        )
    except Exception as e:
        raise click.ClickException(str(e))

@cli.command()
@click.option("--project", "project_id", default=None, help="GCP project. Defaults to current gcloud project.")
@click.option("--zone", "zones", multiple=True, help="Zone to inspect. Can be passed multiple times.")
@click.option("--quota", "quota_overrides", multiple=True,
              help="Expected TPU quota override: zone:type-schedule=cores, e.g. us-central1-a:v5p-preemptible=192")
def quota(project_id, zones, quota_overrides):
    """Run quota usage profiler."""
    from jobman.profilers.quota_report import main as run_quota_report
    try:
        run_quota_report(project_id=project_id, zones=zones, quota_overrides=quota_overrides)
    except Exception as e:
        raise click.ClickException(str(e))

@cli.command()
def storage():
    """Run storage usage profiler."""
    from jobman.profilers.storage_report import main as run_storage_report
    run_storage_report()

@cli.command(name="queue")
@click.argument("config_path", type=click.Path(), default="queue_machines/tasks.yaml", required=False)
@click.option("--reset", type=str, default=None, help="Reset a specific task (mark as not done, clear running)")
@click.option("--reset-all", is_flag=True, help="Reset all tasks in the queue")
@click.option("--reset-failed", is_flag=True, help="Reset all failed tasks (mark as not done so they retry)")
@click.option("--prioritize", type=str, default=None, help="Mark a task as priority (will be picked first)")
@click.option("--task", type=str, default=None, help="Show details for a specific task")
@click.option("--cleanup", is_flag=True, help="Remove stale 'running' entries for jobs that are not actually running")
@click.option("--done", is_flag=True, help="Show all completed tasks (including hidden)")
@click.option("--validate", "validate_queue", is_flag=True, help="Validate queue YAML and task run blocks")
@click.option("--repair", is_flag=True, help="Repair queue state by recovering backups and cleaning stale entries")
@click.option("--shard-stats", is_flag=True, help="Query GCS _SUCCESS markers and show completed/remaining resumable shards")
@click.option("--shard-stats-ttl", default=300, show_default=True, help="Seconds to reuse cached unfinished shard stats")
@click.option("--refresh-shard-stats", is_flag=True, help="Ignore cached shard stats and refresh from GCS")
@click.option(
    "--skip-done-check/--check-done",
    default=True,
    show_default=True,
    help="Trust tasks marked DONE without rechecking terminal status or GCS shards.",
)
def queue_status(config_path, reset, reset_all, reset_failed, prioritize, task, cleanup, done, validate_queue, repair, shard_stats, shard_stats_ttl, refresh_shard_stats, skip_done_check):
    """View or manage task queue status."""
    from jobman.queue import Queue

    if not Path(config_path).exists():
        print(f"Queue config not found: {config_path}")
        return

    logger = setup_logger(stdout=True)
    q = Queue(config_path, logger)

    def _running_job_sets():
        from jobman.jobman import JobMan
        from jobman.job import Job
        jm = JobMan()
        running_job_ids = set()
        known_job_ids = set()
        active_statuses = {"RUNNING", "RUNNING_TASK", "READY", "IDLE", "REQUESTING", "QUEUED", "QUEUEING"}
        with jm.with_meta_lock() as meta:
            for job_id, job_meta in meta.items():
                known_job_ids.add(job_id)
                session_name = job_meta.get('session_name', f'job_{job_id}')
                job_dir = job_meta.get('job_dir')
                job_status = Job.read_status(job_dir) if job_dir else None
                if jm.check_tmux_session(session_name):
                    running_job_ids.add(job_id)
                elif job_status in active_statuses:
                    # Be conservative: controller/tmux visibility can race or be
                    # unavailable from restricted shells, while the TPU task may
                    # still be alive. Do not auto-release these claims.
                    running_job_ids.add(job_id)
        return running_job_ids, known_job_ids

    def _validate_queue():
        errors = []
        warnings = []
        seen = {}
        expected_shards = {
            'mmmu_pro_vision': '1730',
            'cv_bench': '128',
            'chartqa': '256',
            'realworldqa': '256',
            'vstar_bench': '64',
        }
        for accel, tasks in q.tasks_by_accelerator.items():
            for task_cfg in tasks:
                task_id = task_cfg.get('id')
                if not task_id:
                    errors.append(f"{accel}: task missing id")
                    continue
                if task_id in seen:
                    previous_accel, previous_task = seen[task_id]
                    shared_keys = ('run', 'repo', 'branch', 'workdir', 'max_jobs', 'max_retries', 'depends_on')
                    if any(task_cfg.get(key) != previous_task.get(key) for key in shared_keys):
                        errors.append(
                            f"duplicate task id with conflicting config: {task_id} "
                            f"({previous_accel}, {accel})"
                        )
                    else:
                        warnings.append(f"{task_id}: shared by {previous_accel} and {accel}")
                else:
                    seen[task_id] = (accel, task_cfg)
                run = task_cfg.get('run', '') or ''
                if '${' in run:
                    errors.append(f"{task_id}: run block contains OmegaConf-style '${{...}}' interpolation")
                for empty_key in ('RUN_NAME', 'MODEL_PATH', 'NUM_HOSTS', 'TP', 'CHIPS_PER_PROCESS_BOUNDS'):
                    if re.search(rf'\b{empty_key}=""', run):
                        errors.append(f"{task_id}: {empty_key} is explicitly empty")
                if 'LOCAL_OUTPUT="/home/rebecca/lmms_eval/"' in run:
                    errors.append(f"{task_id}: LOCAL_OUTPUT points at lmms_eval root")
                if 'GCS_OUTPUT="gs://rebecca_central1/lmms_eval/"' in run:
                    errors.append(f"{task_id}: GCS_OUTPUT points at lmms_eval bucket root")
                if 'RESUME_SHARDED=1' in run:
                    shard_match = re.search(r'RESUME_TOTAL_SHARDS="([^"]+)"', run)
                    if not shard_match:
                        errors.append(f"{task_id}: RESUME_SHARDED=1 but RESUME_TOTAL_SHARDS is missing")
                    else:
                        shard_count = shard_match.group(1)
                        task_match = re.search(r'TASKS="([^"]+)"', run)
                        task_name = task_match.group(1) if task_match else ''
                        for token, expected in expected_shards.items():
                            if token in task_name and shard_count != expected:
                                errors.append(
                                    f"{task_id}: RESUME_TOTAL_SHARDS={shard_count}, expected {expected} for {token}"
                                )
                else:
                    warnings.append(f"{task_id}: RESUME_SHARDED is not enabled")

        if warnings:
            print("Warnings:")
            for msg in warnings:
                print(f"  - {msg}")
        if errors:
            print("Validation failed:")
            for msg in errors:
                print(f"  - {msg}")
            raise SystemExit(1)
        print(f"Queue validation passed: {len(seen)} task(s)")

    def _repair_queue_state(verbose=True):
        running_job_ids, known_job_ids = _running_job_sets()
        cleaned_count = 0
        with q._with_state_lock() as state:
            tasks_state = state.get('tasks', {})
            for task_id, task_state in tasks_state.items():
                running = task_state.get('running', [])
                stale = []
                for entry in running:
                    if entry.get('external', False):
                        continue
                    job_id = entry.get('job_id')
                    if job_id not in running_job_ids or job_id not in known_job_ids:
                        stale.append(entry)
                for entry in stale:
                    running.remove(entry)
                    history = task_state.setdefault('history', [])
                    from datetime import datetime
                    history.append({
                        'job_id': entry.get('job_id'),
                        'started': entry.get('started'),
                        'ended': datetime.now().isoformat(),
                        'status': 'stale_cleanup'
                    })
                    if verbose:
                        print(f"  Repaired: released stale claim for task '{task_id}' job {entry.get('job_id')}")
                    cleaned_count += 1
                task_state['running'] = running
        if verbose:
            print(f"Repair complete: cleaned {cleaned_count} stale running entr{'y' if cleaned_count == 1 else 'ies'}.")
            print(f"State file: {q.state_path}")
        elif cleaned_count:
            print(f"Auto-repaired {cleaned_count} stale running entr{'y' if cleaned_count == 1 else 'ies'}.")
        return cleaned_count

    def _resume_total_shards(task_cfg):
        run = task_cfg.get('run', '') or ''
        if 'RESUME_SHARDED=1' not in run:
            return "-"
        shard_match = re.search(r'RESUME_TOTAL_SHARDS="?([0-9]+)"?', run)
        return shard_match.group(1) if shard_match else "?"

    job_tpu_cache = {}
    job_meta_cache = None

    def _job_meta():
        nonlocal job_meta_cache
        if job_meta_cache is not None:
            return job_meta_cache
        from jobman.jobman import JobMan
        jm = JobMan()
        with jm.with_meta_lock() as meta:
            job_meta_cache = dict(meta)
        return job_meta_cache

    def _job_tpu_name(job_id):
        raw_job_id = str(job_id)
        lookup_job_id = raw_job_id.zfill(6) if raw_job_id.isdigit() else raw_job_id
        if lookup_job_id in job_tpu_cache:
            return job_tpu_cache[lookup_job_id]

        meta = _job_meta().get(lookup_job_id, {})
        config_path = meta.get('config_path') or (Path(meta.get('job_dir', '')) / "config.yaml" if meta.get('job_dir') else None)
        candidate_paths = []
        if config_path:
            candidate_paths.append(Path(config_path))
        if meta.get('job_dir'):
            candidate_paths.append(Path(meta['job_dir']) / "config.yaml")
        candidate_paths.extend((Path(q.config_path).parent.parent / "jobs").glob(f"*/*{lookup_job_id}/config.yaml"))
        candidate_paths.extend((Path(q.config_path).parent.parent / "jobs").glob(f"*/{lookup_job_id}/config.yaml"))
        candidate_paths.extend(Path("/home/rebecca/repo/jobman/jobs").glob(f"*/{lookup_job_id}/config.yaml"))

        def _scan_tpu_name(candidate):
            try:
                in_tpu_block = False
                for line in candidate.read_text().splitlines():
                    if re.match(r"^tpu:\s*$", line):
                        in_tpu_block = True
                        continue
                    if in_tpu_block and re.match(r"^\S", line):
                        break
                    match = re.match(r"^\s+name:\s*(.+?)\s*$", line)
                    if in_tpu_block and match:
                        return match.group(1).strip("\"'")
            except Exception:
                return None
            return None

        name = meta.get('name', '?')
        for candidate in candidate_paths:
            try:
                if not candidate.exists():
                    continue
                cfg = OmegaConf.load(candidate)
                tpu_name = OmegaConf.select(cfg, "tpu.name")
                if tpu_name:
                    name = str(tpu_name)
                    break
                scanned_tpu_name = _scan_tpu_name(candidate)
                if scanned_tpu_name:
                    name = scanned_tpu_name
                    break
            except Exception:
                scanned_tpu_name = _scan_tpu_name(candidate)
                if scanned_tpu_name:
                    name = scanned_tpu_name
                    break
                continue
        job_tpu_cache[lookup_job_id] = name
        return name

    def _latest_task_log(task_id, job_id):
        task_log_dir = Path(q.config_path).parent.parent / "jobs" / "tasks" / task_id
        if not task_log_dir.exists():
            return None
        logs = sorted(
            task_log_dir.glob(f"run_*_job{job_id}_worker_0.log"),
            key=lambda p: (p.stat().st_mtime, str(p)),
        )
        return logs[-1] if logs else None

    def _current_shards_from_log(task_id, job_id):
        log_path = _latest_task_log(task_id, job_id)
        if not log_path:
            return ""
        active = {}
        latest = {}
        for line in _tail_text(log_path, lines=5000):
            start = re.search(r'\[(?P<host>[^\]]+)\]\s+RESUME SHARD (?P<shard>\d+)/(?P<total>\d+)', line)
            if start:
                host = start.group('host')
                worker_match = re.search(r'-w-(\d+)$', host)
                worker = f"w{worker_match.group(1)}" if worker_match else host
                shard = start.group('shard')
                active[worker] = shard
                latest[worker] = shard
                continue
            done = re.search(r'\[(?P<host>[^\]]+)\]\s+(?:COMPLETE shard-|RESUME SHARD )(?P<shard>\d+)(?:\s|/|$)', line)
            if done and ("COMPLETE shard-" in line or " exit=" in line):
                host = done.group('host')
                worker_match = re.search(r'-w-(\d+)$', host)
                worker = f"w{worker_match.group(1)}" if worker_match else host
                shard = done.group('shard')
                if active.get(worker) == shard:
                    active.pop(worker, None)
        current = active or latest
        if not current:
            return ""
        def worker_key(item):
            worker, _ = item
            m = re.match(r'w(\d+)$', worker)
            return (int(m.group(1)) if m else 999, worker)
        return ",".join(f"{worker}:{shard}" for worker, shard in sorted(current.items(), key=worker_key))

    def _running_job_label(task_id, job_id):
        tpu_name = _job_tpu_name(job_id)
        shards = _current_shards_from_log(task_id, job_id)
        if shards:
            return f"{job_id}@{tpu_name} {shards}"
        return f"{job_id}@{tpu_name}"

    def _gcs_output_prefix(task_cfg):
        run = task_cfg.get('run', '') or ''
        match = re.search(r'GCS_OUTPUT="([^"]+)"', run)
        if not match:
            match = re.search(r"GCS_OUTPUT='([^']+)'", run)
        if not match:
            return None
        prefix = match.group(1)
        task_id = task_cfg.get('id', '')
        run_name_match = re.search(r'run_name="([^"]+)"', run)
        run_name = run_name_match.group(1) if run_name_match else task_id
        run_name = run_name.replace("$task_id", task_id).replace("${task_id}", task_id)
        prefix = prefix.replace("$run_name", run_name).replace("${run_name}", run_name)
        prefix = prefix.replace("$task_id", task_id).replace("${task_id}", task_id)
        return prefix.rstrip("/")

    shard_stats_cache = {}
    shard_stats_cache_file = Path(q.config_path).with_suffix(".shard_stats_cache.json")
    shard_stats_cache_dirty = False

    def _load_persistent_shard_stats_cache():
        if refresh_shard_stats or not shard_stats_cache_file.exists():
            return {}
        try:
            data = json.loads(shard_stats_cache_file.read_text())
        except Exception:
            return {}
        if data.get("version") != 1:
            return {}
        prefixes = data.get("prefixes", {})
        return prefixes if isinstance(prefixes, dict) else {}

    persistent_shard_stats_cache = _load_persistent_shard_stats_cache()

    def _persistent_shard_stats_get(prefix, total):
        if refresh_shard_stats:
            return None
        entry = persistent_shard_stats_cache.get(prefix)
        if not isinstance(entry, dict):
            return None
        try:
            count = int(entry["count"])
            cached_total = int(entry.get("total", total))
            updated_at = float(entry["updated_at"])
        except Exception:
            return None
        if str(cached_total) != str(total):
            return None
        if entry.get("complete") or count >= int(total):
            return count
        if shard_stats_ttl < 0:
            return None
        if time.time() - updated_at <= shard_stats_ttl:
            return count
        return None

    def _persistent_shard_stats_set(prefix, count, total):
        nonlocal shard_stats_cache_dirty
        try:
            count = int(count)
            total = int(total)
        except Exception:
            return
        persistent_shard_stats_cache[prefix] = {
            "count": count,
            "total": total,
            "updated_at": time.time(),
            "complete": count >= total,
        }
        shard_stats_cache_dirty = True

    def _write_persistent_shard_stats_cache():
        if not shard_stats_cache_dirty:
            return
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "prefixes": persistent_shard_stats_cache,
        }
        try:
            tmp_path = shard_stats_cache_file.with_name(shard_stats_cache_file.name + ".tmp")
            tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            tmp_path.replace(shard_stats_cache_file)
        except Exception:
            pass

    atexit.register(_write_persistent_shard_stats_cache)

    def _completed_shard_count(task_cfg):
        prefix = _gcs_output_prefix(task_cfg)
        if not prefix:
            return None
        total = _resume_total_shards(task_cfg)
        if total in ("-", "?"):
            return None
        if prefix in shard_stats_cache:
            return shard_stats_cache[prefix]
        cached = _persistent_shard_stats_get(prefix, total)
        if cached is not None:
            shard_stats_cache[prefix] = cached
            return cached
        url = f"{prefix}/shard-*/_SUCCESS"
        try:
            result = subprocess.run(
                ["gcloud", "storage", "ls", url],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60,
            )
        except Exception:
            shard_stats_cache[prefix] = None
            return None
        if result.returncode != 0:
            stderr = result.stderr.lower()
            if "matched no objects" in stderr or "one or more urls matched no objects" in stderr:
                shard_stats_cache[prefix] = 0
                _persistent_shard_stats_set(prefix, 0, total)
                return 0
            shard_stats_cache[prefix] = None
            return None
        count = sum(1 for line in result.stdout.splitlines() if line.strip().endswith("_SUCCESS"))
        shard_stats_cache[prefix] = count
        _persistent_shard_stats_set(prefix, count, total)
        return count

    def _prefetch_shard_counts(task_cfgs):
        prefixes = []
        prefix_totals = {}
        prefix_tasks = {}
        for task_cfg in task_cfgs:
            total = _resume_total_shards(task_cfg)
            prefix = _gcs_output_prefix(task_cfg)
            if total not in ("-", "?") and prefix:
                prefix_totals[prefix] = total
                prefix_tasks[prefix] = task_cfg
            if total not in ("-", "?") and prefix and prefix not in shard_stats_cache:
                cached = _persistent_shard_stats_get(prefix, total)
                if cached is not None:
                    shard_stats_cache[prefix] = cached
                    continue
                prefixes.append(prefix)
        prefixes = sorted(set(prefixes))
        if not prefixes:
            return
        if len(prefixes) <= 5:
            for prefix in prefixes:
                if prefix not in shard_stats_cache:
                    _completed_shard_count(prefix_tasks[prefix])
            return
        counts = {prefix: 0 for prefix in prefixes}
        parents = {}
        for prefix in prefixes:
            parent = prefix.rsplit("/", 1)[0]
            parents.setdefault(parent, []).append(prefix)
        any_successful_listing = False
        for parent, parent_prefixes in parents.items():
            url = f"{parent}/*/shard-*/_SUCCESS"
            try:
                result = subprocess.run(
                    ["gcloud", "storage", "ls", url],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=180,
                )
            except Exception:
                for prefix in parent_prefixes:
                    shard_stats_cache[prefix] = None
                continue
            if result.returncode != 0 and not result.stdout.strip():
                for prefix in parent_prefixes:
                    shard_stats_cache[prefix] = None
                continue
            any_successful_listing = True
            for line in result.stdout.splitlines():
                path = line.strip()
                if not path.endswith("_SUCCESS"):
                    continue
                for prefix in parent_prefixes:
                    if path.startswith(prefix + "/"):
                        counts[prefix] += 1
                        break
        if not any_successful_listing:
            for prefix in prefixes:
                shard_stats_cache.setdefault(prefix, None)
            return
        shard_stats_cache.update(counts)
        for prefix, count in counts.items():
            total = prefix_totals.get(prefix)
            if total:
                _persistent_shard_stats_set(prefix, count, total)

    def _shard_progress(task_cfg, task_state=None):
        total = _resume_total_shards(task_cfg)
        if total in ("-", "?"):
            return "-"
        if skip_done_check and task_state and task_state.get('done', False):
            return f"{total}/{total}"
        completed = _completed_shard_count(task_cfg)
        if completed is None:
            return f"?/{total}"
        return f"{completed}/{total}"

    def _shards_left(task_cfg, task_state=None):
        total = _resume_total_shards(task_cfg)
        if total in ("-", "?"):
            return "-"
        if skip_done_check and task_state and task_state.get('done', False):
            return "0"
        completed = _completed_shard_count(task_cfg)
        if completed is None:
            return "?"
        return str(max(int(total) - completed, 0))

    if validate_queue:
        _validate_queue()
        return

    if repair:
        _repair_queue_state()
        return

    _repair_queue_state(verbose=False)
    if shard_stats and not task:
        with q._with_state_lock() as state:
            tasks_state = state.get('tasks', {})
            tasks_to_check = [
                task_cfg
                for task_cfg in q.all_tasks.values()
                if not skip_done_check or not tasks_state.get(task_cfg.get('id'), {}).get('done', False)
            ]
        _prefetch_shard_counts(tasks_to_check)
        _write_persistent_shard_stats_cache()

    if cleanup:
        # Find jobs that are actually running (have active tmux sessions AND exist in metadata)
        running_job_ids = set()
        known_job_ids = set()  # All jobs in metadata (running or not)
        try:
            running_job_ids, known_job_ids = _running_job_sets()
        except Exception:
            pass

        # Clean up stale entries:
        # 1. Jobs that exist in metadata but don't have active tmux sessions
        # 2. Jobs that don't exist in metadata at all (deleted jobs)
        cleaned_count = 0
        with q._with_state_lock() as state:
            tasks_state = state.get('tasks', {})
            for task_id, task_state in tasks_state.items():
                running = task_state.get('running', [])
                stale = []
                for r in running:
                    if r.get('external', False):
                        continue
                    job_id = r.get('job_id')
                    # Stale if: job not running OR job not in metadata (deleted)
                    if job_id not in running_job_ids or job_id not in known_job_ids:
                        stale.append(r)

                for entry in stale:
                    running.remove(entry)
                    # Add to history as interrupted
                    history = task_state.setdefault('history', [])
                    from datetime import datetime
                    job_id = entry.get('job_id')
                    reason = "deleted" if job_id not in known_job_ids else "stopped"
                    history.append({
                        'job_id': job_id,
                        'started': entry.get('started'),
                        'ended': datetime.now().isoformat(),
                        'status': 'stale_cleanup'
                    })
                    print(f"  Cleaned: task '{task_id}' was claimed by {reason} job {job_id}")
                    cleaned_count += 1
                task_state['running'] = running

        if cleaned_count > 0:
            print(f"\nCleaned up {cleaned_count} stale entry/entries.")
        else:
            print("No stale entries found.")
        return

    if done:
        # Show all completed tasks (including hidden ones)
        with q._with_state_lock() as state:
            tasks_state = state.get('tasks', {})

            rows = []
            seen_task_ids = set()
            for accel, tasks in q.tasks_by_accelerator.items():
                for task in tasks:
                    task_id = task['id']
                    if task_id in seen_task_ids:
                        continue
                    seen_task_ids.add(task_id)
                    is_hidden = task.get('hide', False)
                    task_state = tasks_state.get(task_id, {})

                    if not task_state.get('done', False):
                        continue

                    # Get last status from history
                    history = task_state.get('history', [])
                    if history:
                        last_entry = history[-1]
                        status = "DONE" if skip_done_check else last_entry.get('status', 'completed').upper()
                        ended = last_entry.get('ended', '?')
                        job_id = last_entry.get('job_id', '?')
                    else:
                        status = "DONE"
                        ended = "?"
                        job_id = "?"

                    run_count = task_state.get('run_count', 0)
                    fail_count = task_state.get('fail_count', 0)
                    hidden_marker = "(H)" if is_hidden else ""

                    row = [
                        f"{task_id} {hidden_marker}".strip(),
                        accel,
                        status,
                        _resume_total_shards(task),
                    ]
                    if shard_stats:
                        row.extend([_shard_progress(task, task_state), _shards_left(task, task_state)])
                    row.extend([
                            job_id,
                            run_count,
                            fail_count if fail_count > 0 else "-",
                            ended[:19] if ended != "?" else "?"  # Trim timestamp
                    ])
                    rows.append(row)

            if rows:
                print(f"\n=== Completed Tasks ({len(rows)} total) ===\n")
                headers = ["Task ID", "Accelerator", "Status", "Total Shards"]
                if shard_stats:
                    headers.extend(["Shard Progress", "Shards Left"])
                headers.extend(["Last Job", "Runs", "Fails", "Completed At"])
                print(_format_responsive_table(rows, headers))
            else:
                print("\nNo completed tasks found.")
        return

    if reset_all:
        with q._with_state_lock() as state:
            state['tasks'] = {}
        print("All tasks have been reset.")
        return

    if reset_failed:
        reset_count = 0
        with q._with_state_lock() as state:
            tasks_state = state.get('tasks', {})
            for task_id, task_state in tasks_state.items():
                # Check if task is done and last status was 'failed'
                if task_state.get('done', False):
                    history = task_state.get('history', [])
                    if history and history[-1].get('status') == 'failed':
                        task_state['done'] = False
                        task_state['running'] = []
                        task_state['fail_count'] = 0  # Reset fail count too
                        reset_count += 1
                        print(f"  Reset: {task_id}")
        print(f"\nReset {reset_count} failed task(s).")
        return

    if prioritize:
        if q.prioritize_task(prioritize):
            print(f"Task '{prioritize}' marked as priority - will be picked first.")
        else:
            print(f"Task '{prioritize}' not found.")
        return

    if reset:
        with q._with_state_lock() as state:
            tasks_state = state.get('tasks', {})
            if reset in tasks_state:
                tasks_state[reset] = {'done': False, 'running': [], 'history': []}
                print(f"Task '{reset}' has been reset.")
            elif reset in q.all_tasks:
                # Task exists in config but not in state yet
                print(f"Task '{reset}' has no state to reset.")
            else:
                print(f"Task '{reset}' not found.")
        return

    if task:
        # Show details for a specific task
        task_config = q.all_tasks.get(task)
        if not task_config:
            print(f"Task '{task}' not found in config.")
            return

        with q._with_state_lock() as state:
            task_state_for_stats = dict(state.get('tasks', {}).get(task, {}))

        print(f"\n=== Task: {task} ===\n")

        # Task configuration
        print("Configuration:")
        print(f"  Accelerator: {task_config.get('accelerator', 'default')}")
        print(f"  Repo: {task_config.get('repo', 'N/A')}")
        print(f"  Branch: {task_config.get('branch', 'main')}")
        print(f"  Env: {task_config.get('env', 'N/A')}")
        print(f"  Workdir: {task_config.get('workdir', 'N/A')}")
        print(f"  Run: {task_config.get('run', 'N/A')}")
        print(f"  Total Shards: {_resume_total_shards(task_config)}")
        if shard_stats:
            print(f"  Shard Progress: {_shard_progress(task_config, task_state_for_stats)}")
            print(f"  Shards Left: {_shards_left(task_config, task_state_for_stats)}")
        print(f"  Max Jobs: {task_config.get('max_jobs', 1)}")
        print(f"  Max Retries: {task_config.get('max_retries') or q.max_retries}")
        depends_on = task_config.get('depends_on')
        if depends_on:
            if isinstance(depends_on, str):
                depends_on = [depends_on]
            print(f"  Depends On: {', '.join(depends_on)}")

        # Task state
        with q._with_state_lock() as state:
            tasks_state = state.get('tasks', {})
            task_state = tasks_state.get(task, {})

            print("\nState:")
            done = task_state.get('done', False)
            running = task_state.get('running', [])
            run_count = task_state.get('run_count', 0)
            fail_count = task_state.get('fail_count', 0)
            priority = task_state.get('priority', False)

            if done:
                history = task_state.get('history', [])
                if history and not skip_done_check:
                    last_status = history[-1].get('status', 'completed')
                    print(f"  Status: DONE ({last_status})")
                else:
                    print(f"  Status: DONE")
            elif running:
                print(f"  Status: RUNNING ({len(running)}/{task_config.get('max_jobs', 1)})")
            elif priority:
                print(f"  Status: PRIORITY (pending)")
            else:
                print(f"  Status: PENDING")

            print(f"  Run Count: {run_count}")
            print(f"  Fail Count: {fail_count}")
            if priority:
                print(f"  Priority: Yes")

            if running:
                print(f"\nCurrently Running:")
                for r in running:
                    job_id = r.get('job_id', '?')
                    print(f"  - {_running_job_label(task, job_id)}, Started: {r.get('started_at') or r.get('started') or '?'}")

            history = task_state.get('history', [])
            if history:
                print(f"\nHistory (last 10 runs):")
                for entry in history[-10:]:
                    job_id = entry.get('job_id', '?')
                    status = entry.get('status', '?')
                    started = entry.get('started_at', '?')
                    ended = entry.get('ended_at', '?')
                    print(f"  - [{status.upper()}] Job {job_id}: {started} -> {ended}")

        # Task logs location
        from jobman.jobman import JobMan
        jm = JobMan()
        try:
            with jm.with_meta_lock() as meta:
                # Find any job to get the jobs directory
                for job_id, job_meta in meta.items():
                    job_dir = job_meta.get('job_dir')
                    if job_dir:
                        tasks_log_dir = Path(job_dir).parent.parent / "tasks" / task
                        if tasks_log_dir.exists():
                            log_files = sorted(tasks_log_dir.glob("run_*.log"))
                            print(f"\nLogs: {tasks_log_dir}")
                            if log_files:
                                print(f"  Files: {len(log_files)} run log(s)")
                                # Show last 3 log files
                                for lf in log_files[-3:]:
                                    print(f"    - {lf.name}")
                        else:
                            print(f"\nLogs: No logs yet (would be at jobs/tasks/{task}/)")
                        break
        except Exception:
            pass

        return

    # Get all jobman jobs to count TPU machines per accelerator
    # Include jobs with active tmux (RUNNING) and stopped jobs (IDLE) - but not deleted ones
    from jobman.jobman import JobMan
    from jobman.job import Job
    jm = JobMan()
    tpu_machines_by_accel = {}  # accelerator -> list of job_ids
    running_jobs = set()  # Jobs with active tmux sessions AND TPU ready
    queueing_jobs = set()  # Jobs with active tmux but waiting for TPU
    try:
        with jm.with_meta_lock() as meta:
            for job_id, job_meta in meta.items():
                job_dir = job_meta.get('job_dir')
                if not job_dir:
                    continue
                config_path_job = Path(job_dir) / 'config.yaml'
                if config_path_job.exists():
                    from omegaconf import OmegaConf
                    job_cfg = OmegaConf.load(config_path_job)
                    # Only count queue-enabled jobs
                    if job_cfg.job.get('queue', {}).get('enabled', False):
                        accel = job_cfg.tpu.accelerator
                        if accel not in tpu_machines_by_accel:
                            tpu_machines_by_accel[accel] = []
                        tpu_machines_by_accel[accel].append(job_id)
                        # Check job status from .job_status file
                        session_name = job_meta.get('session_name', f'job_{job_id}')
                        has_tmux = jm.check_tmux_session(session_name)
                        if has_tmux:
                            job_status = Job.read_status(job_dir)
                            if job_status in {"RUNNING", "RUNNING_TASK", "READY", "IDLE"}:
                                running_jobs.add(job_id)
                            elif job_status in {"REQUESTING", "QUEUED", "QUEUEING", "PREEMPTED"} or job_status is None:
                                # REQUESTING/QUEUED/PREEMPTED/no status file = waiting for TPU
                                queueing_jobs.add(job_id)
                            else:
                                # Other statuses with tmux = assume queueing
                                queueing_jobs.add(job_id)
    except Exception:
        pass  # If we can't read meta, just skip TPU count

    # Display queue status grouped by accelerator
    with q._with_state_lock() as state:
        tasks_state = state.get('tasks', {})
        rendered_task_lists = {}

        for accel, tasks in q.tasks_by_accelerator.items():
            rows = []
            # Stats for this accelerator
            total_tasks = len(tasks)
            done_count = 0
            running_count = 0
            pending_count = 0
            waiting_count = 0
            failed_count = 0
            hidden_pending = 0
            hidden_waiting = 0
            completed_hidden = 0
            active_jobs = set()  # Unique job IDs currently running tasks

            for task in tasks:
                task_id = task['id']
                max_jobs = task.get('max_jobs', 1)
                is_hidden = task.get('hide', False)

                task_state = tasks_state.get(task_id, {})
                done = task_state.get('done', False)
                # Filter stale entries: only show jobs that are actually running
                running = [r for r in task_state.get('running', [])
                          if r.get('external', False) or r.get('job_id') in running_jobs]
                run_count = task_state.get('run_count', 0)
                fail_count = task_state.get('fail_count', 0)

                # Determine status
                if done:
                    done_count += 1
                    # Check last history entry to show more specific status
                    history = task_state.get('history', [])
                    if history and not skip_done_check:
                        last_status = history[-1].get('status', 'completed')
                        if last_status == 'failed':
                            status = "FAILED"
                            failed_count += 1
                        elif last_status == 'interrupted':
                            status = "INTERRUPTED"
                        else:
                            status = "DONE"
                    else:
                        status = "DONE"
                elif running:
                    running_count += 1
                    status = f"RUNNING ({len(running)}/{max_jobs})"
                    for r in running:
                        active_jobs.add(r.get('job_id', '?'))
                else:
                    priority = task_state.get('priority', False)
                    max_retries = task.get('max_retries') or q.max_retries

                    # Check if waiting on dependencies
                    depends_on = task.get('depends_on')
                    waiting_on_dep = False
                    if depends_on:
                        if isinstance(depends_on, str):
                            depends_on = [depends_on]
                        for dep_id in depends_on:
                            dep_state = tasks_state.get(dep_id, {})
                            if not dep_state.get('done', False):
                                waiting_on_dep = True
                                break
                            # Also check if dependency failed (won't run)
                            dep_history = dep_state.get('history', [])
                            if dep_history and dep_history[-1].get('status') == 'failed':
                                waiting_on_dep = True
                                break

                    if priority:
                        status = "PRIORITY"
                        pending_count += 1
                    elif waiting_on_dep:
                        status = "WAITING"
                        waiting_count += 1
                    elif fail_count > 0:
                        status = f"RETRY ({fail_count}/{max_retries})"
                        pending_count += 1
                    else:
                        status = "PENDING"
                        pending_count += 1

                # Decide whether to show this task
                # Hidden tasks only show if RUNNING or FAILED
                show_task = True
                if done:
                    show_task = False
                    completed_hidden += 1
                elif is_hidden:
                    if status == "WAITING":
                        show_task = False
                        hidden_waiting += 1
                    elif status == "PENDING":
                        show_task = False
                        hidden_pending += 1
                    # RUNNING, FAILED, RETRY, PRIORITY always show

                if show_task:
                    running_jobs_str = "; ".join(
                        _running_job_label(task_id, r.get('job_id', '?')) for r in running
                    ) if running else "-"
                    fails_str = str(fail_count) if fail_count > 0 else "-"
                    row = [
                        task_id,
                        status,
                        running_jobs_str,
                        _resume_total_shards(task),
                    ]
                    if shard_stats:
                        row.extend([_shard_progress(task, task_state), _shards_left(task, task_state)])
                    row.extend([
                        run_count,
                        fails_str
                    ])
                    rows.append(row)

            # Also check for jobs running tasks that were removed from config
            # (tasks in state but not in current config)
            for task_id, task_state in tasks_state.items():
                if task_id not in q.all_tasks:  # Task removed from config
                    running = [r for r in task_state.get('running', [])
                              if r.get('external', False) or r.get('job_id') in running_jobs]
                    for r in running:
                        active_jobs.add(r.get('job_id', '?'))

            if rows or completed_hidden > 0 or hidden_pending > 0 or hidden_waiting > 0:
                task_signature = tuple(task['id'] for task in tasks)
                shared_with = rendered_task_lists.get(task_signature)
                rendered_task_lists.setdefault(task_signature, accel)
                print(f"\n=== {accel} ===")
                machine_ids = set(tpu_machines_by_accel.get(accel, []))
                accel_running = running_jobs & machine_ids
                accel_queueing = queueing_jobs & machine_ids
                # Working = TPU ready AND running a task
                working_ids = sorted(active_jobs & accel_running)
                # Idle = TPU ready but NOT running a task
                idle_ids = sorted(accel_running - active_jobs)
                # Waiting for TPU = has tmux but TPU not ready (queueing/preempted)
                waiting_tpu_ids = sorted(accel_queueing)
                # Stopped = no tmux session (job was stopped but may still be in metadata)
                stopped_ids = sorted(machine_ids - accel_running - accel_queueing)
                print(
                    _format_worker_summary(
                        [
                            ("working", working_ids),
                            ("idle", idle_ids),
                            ("waiting", waiting_tpu_ids),
                            ("stopped", stopped_ids),
                        ]
                    )
                )
                print(
                    _wrap_output_line(
                        f"Tasks: {done_count} done | {running_count} running | {pending_count} pending | "
                        f"{waiting_count} waiting | {total_tasks} total"
                    )
                )
                if rows and not shared_with:
                    headers = ["Task ID", "Status", "Running Jobs", "Total Shards"]
                    if shard_stats:
                        headers.extend(["Shard Progress", "Shards Left"])
                    headers.extend(["Runs", "Fails"])
                    print(_format_responsive_table(rows, headers))
                elif shared_with:
                    print(_wrap_output_line(f"Task list shared with {shared_with}; see that section above."))
                if completed_hidden and not shared_with:
                    print(f"Completed: {completed_hidden} hidden (use --done to view)")
                if hidden_pending > 0 or hidden_waiting > 0:
                    hidden_parts = []
                    if hidden_pending > 0:
                        hidden_parts.append(f"{hidden_pending} pending")
                    if hidden_waiting > 0:
                        hidden_parts.append(f"{hidden_waiting} waiting")
                    print(f"Hidden: {', '.join(hidden_parts)} (use --task <id> to view)")

        # Show tasks that were removed from config but still running (once, outside accel loop)
        removed_running_tasks = []
        for task_id, task_state in tasks_state.items():
            if task_id not in q.all_tasks:
                running = [r for r in task_state.get('running', [])
                          if r.get('external', False) or r.get('job_id') in running_jobs]
                if running:
                    job_ids = [r.get('job_id', '?') for r in running]
                    removed_running_tasks.append((task_id, job_ids))
        if removed_running_tasks:
            print(f"\n=== Removed tasks still running ===")
            for task_id, job_ids in removed_running_tasks:
                print(f"  {task_id}: {' '.join(job_ids)}")

    # Show state file location
    print("\n" + _wrap_output_line(f"State file: {q.state_path}"))
    
@cli.command(name="ssh")
@click.argument("job_id")
@click.option("--worker", default=0, type=int, help="TPU worker index to SSH into")
def ssh(job_id, worker):
    cfg = get_cfg(job_id)
    ssh_cmd = [
        "gcloud", "alpha", "compute", "tpus", "tpu-vm", "ssh",
        f"{cfg.job.remote_user}@{cfg.tpu.name}",
        "--zone", cfg.tpu.zone,
        f"--worker={worker}",
    ]
    private_key = getattr(cfg, "ssh", {}).get("private_key", None)
    if private_key:
        key_path = str(Path(private_key).expanduser())
        ssh_cmd.extend(["--ssh-flag=-i", f"--ssh-flag={key_path}"])
    subprocess.run(ssh_cmd)
    
@cli.command("run")
@click.argument("job_id")
@click.option("--cmd-only", is_flag=True, help="Run the main command only")
@click.option("--force", is_flag=True, help="Force re-run ALL setup steps (SSH, gcsfuse, venv, prefix)")
@click.option("--force-prefix", is_flag=True, help="Force re-run only the prefix scripts")
def run(job_id, cmd_only, force, force_prefix):
    """Run a job by job_id using job.py's argparse main."""
    from jobman.job import Job
    cfg = get_cfg(job_id)
    job = Job(cfg)
    if cmd_only:
        job.execute()
    else:
        job.run(force=force, force_prefix=force_prefix)

# @cli.command(name="tpu")
# @click.argument("job_id")
# def tpu(job_id):
#     """Request a TPU for a given job_id."""
#     # 直接调用 tpu.main()，并把参数传进去
#     from jobman.tpu import TPU
#     cfg = get_cfg(job_id)
#     tpu = TPU(cfg)
#     tpu.request()
    
# @cli.command(name="ssh")
# @click.argument("job_id")
# def ssh(job_id):
#     """Request a TPU for a given job_id."""
#     from jobman.ssh import SSH
#     cfg = get_cfg(job_id)
#     ssh = SSH(cfg)
#     ssh.setup()
    
# @cli.command(name="gcsfuse")
# @click.argument("job_id")
# def gcsfuse(job_id):
#     """Request a TPU for a given job_id."""
#     from jobman.gcsfuse import GCSFUSE
#     cfg = get_cfg(job_id)
#     gcsfuse = GCSFUSE(cfg)
#     gcsfuse.setup()
    
# @cli.command(name="docker")
# @click.argument("job_id")
# def docker(job_id):
#     """Request a TPU for a given job_id."""
#     from jobman.envs.docker import DOCKER
#     cfg = get_cfg(job_id)
#     logger = setup_logger(log_file=Path(cfg.job.dir)/'logs'/'job.log')
#     docker = DOCKER(cfg, logger)
#     docker.setup()
  
# @cli.command(name="conda")
# @click.argument("job_id")
# def conda(job_id):
#     """Request a TPU for a given job_id."""
#     from jobman.envs.conda import CONDA
#     cfg = get_cfg(job_id)
#     logger = setup_logger(log_file=Path(cfg.job.dir)/'logs'/'job.log')
#     conda = CONDA(cfg, logger)
#     conda.setup()  

# @cli.command(name="venv")
# @click.argument("job_id")
# def venv(job_id):
#     """Request a TPU for a given job_id."""
#     from jobman.envs.venv import VENV
#     cfg = get_cfg(job_id)
#     logger = setup_logger(log_file=Path(cfg.job.dir)/'logs'/'job.log')
#     venv = VENV(cfg, logger)
#     venv.setup()  
