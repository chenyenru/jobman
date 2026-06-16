# jobman/cli.py
import os
import re
import click
import subprocess
from pathlib import Path
from omegaconf import OmegaConf

from jobman.jobman import JobMan

from jobman.utils import setup_logger

CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"]}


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
def queue_status(config_path, reset, reset_all, reset_failed, prioritize, task, cleanup, done, validate_queue, repair):
    """View or manage task queue status."""
    from tabulate import tabulate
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
        seen = set()
        expected_shards = {
            'mmmu_pro_vision': '2048',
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
                    errors.append(f"duplicate task id: {task_id}")
                seen.add(task_id)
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

    if validate_queue:
        _validate_queue()
        return

    if repair:
        _repair_queue_state()
        return

    _repair_queue_state(verbose=False)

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
        from tabulate import tabulate
        with q._with_state_lock() as state:
            tasks_state = state.get('tasks', {})

            rows = []
            for accel, tasks in q.tasks_by_accelerator.items():
                for task in tasks:
                    task_id = task['id']
                    is_hidden = task.get('hide', False)
                    task_state = tasks_state.get(task_id, {})

                    if not task_state.get('done', False):
                        continue

                    # Get last status from history
                    history = task_state.get('history', [])
                    if history:
                        last_entry = history[-1]
                        status = last_entry.get('status', 'completed').upper()
                        ended = last_entry.get('ended', '?')
                        job_id = last_entry.get('job_id', '?')
                    else:
                        status = "DONE"
                        ended = "?"
                        job_id = "?"

                    run_count = task_state.get('run_count', 0)
                    fail_count = task_state.get('fail_count', 0)
                    hidden_marker = "(H)" if is_hidden else ""

                    rows.append([
                        f"{task_id} {hidden_marker}".strip(),
                        accel,
                        status,
                        _resume_total_shards(task),
                        job_id,
                        run_count,
                        fail_count if fail_count > 0 else "-",
                        ended[:19] if ended != "?" else "?"  # Trim timestamp
                    ])

            if rows:
                print(f"\n=== Completed Tasks ({len(rows)} total) ===\n")
                headers = ["Task ID", "Accelerator", "Status", "Total Shards", "Last Job", "Runs", "Fails", "Completed At"]
                print(tabulate(rows, headers=headers, tablefmt="github"))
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
                if history:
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
                    print(f"  - Job: {r.get('job_id', '?')}, Started: {r.get('started_at', '?')}")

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

        for accel, tasks in q.tasks_by_accelerator.items():
            rows = []
            # Stats for this accelerator
            total_tasks = len(tasks)
            done_count = 0
            running_count = 0
            pending_count = 0
            waiting_count = 0
            failed_count = 0
            hidden_done = 0
            hidden_pending = 0
            hidden_waiting = 0
            active_jobs = set()  # Unique job IDs currently running tasks

            for task in tasks:
                task_id = task['id']
                max_jobs = task.get('max_jobs', 1)
                is_hidden = task.get('hide', False)

                task_state = tasks_state.get(task_id, {})
                done = task_state.get('done', False)
                # Filter stale entries: only show jobs that are actually running
                running = [r for r in task_state.get('running', [])
                          if r.get('job_id') in running_jobs]
                run_count = task_state.get('run_count', 0)
                fail_count = task_state.get('fail_count', 0)

                # Determine status
                if done:
                    done_count += 1
                    # Check last history entry to show more specific status
                    history = task_state.get('history', [])
                    if history:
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
                if is_hidden:
                    if status == "DONE" or status == "INTERRUPTED":
                        show_task = False
                        hidden_done += 1
                    elif status == "WAITING":
                        show_task = False
                        hidden_waiting += 1
                    elif status == "PENDING":
                        show_task = False
                        hidden_pending += 1
                    # RUNNING, FAILED, RETRY, PRIORITY always show

                if show_task:
                    running_jobs_str = ", ".join(r.get('job_id', '?') for r in running) if running else "-"
                    fails_str = str(fail_count) if fail_count > 0 else "-"
                    rows.append([
                        task_id,
                        status,
                        running_jobs_str,
                        _resume_total_shards(task),
                        run_count,
                        fails_str
                    ])

            # Also check for jobs running tasks that were removed from config
            # (tasks in state but not in current config)
            for task_id, task_state in tasks_state.items():
                if task_id not in q.all_tasks:  # Task removed from config
                    running = [r for r in task_state.get('running', [])
                              if r.get('job_id') in running_jobs]
                    for r in running:
                        active_jobs.add(r.get('job_id', '?'))

            if rows or hidden_done > 0 or hidden_pending > 0 or hidden_waiting > 0:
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
                print(f"Working: {' '.join(working_ids) if working_ids else 'none'} ({len(working_ids)})")
                print(f"Idle: {' '.join(idle_ids) if idle_ids else 'none'} ({len(idle_ids)})")
                if waiting_tpu_ids:
                    print(f"Waiting for TPU: {' '.join(waiting_tpu_ids)} ({len(waiting_tpu_ids)})")
                if stopped_ids:
                    print(f"Stopped: {' '.join(stopped_ids)} ({len(stopped_ids)})")
                print(f"Tasks: {done_count} done, {running_count} running, {pending_count} pending, {waiting_count} waiting ({total_tasks} total)")
                if rows:
                    headers = ["Task ID", "Status", "Running Jobs", "Total Shards", "Runs", "Fails"]
                    print(tabulate(rows, headers=headers, tablefmt="github"))
                if hidden_done > 0 or hidden_pending > 0 or hidden_waiting > 0:
                    hidden_parts = []
                    if hidden_done > 0:
                        hidden_parts.append(f"{hidden_done} done")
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
                          if r.get('job_id') in running_jobs]
                if running:
                    job_ids = [r.get('job_id', '?') for r in running]
                    removed_running_tasks.append((task_id, job_ids))
        if removed_running_tasks:
            print(f"\n=== Removed tasks still running ===")
            for task_id, job_ids in removed_running_tasks:
                print(f"  {task_id}: {' '.join(job_ids)}")

    # Show state file location
    print(f"\nState file: {q.state_path}")
    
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
