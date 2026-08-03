> **Archived Jobman v3 documentation.** This document describes the legacy
> implementation that predates Jobman v4. It is preserved for historical
> reference and may not match the current code. See the [archive index](INDEX.md).

---

# Jobman Reliability Changes

This note documents the reliability work added for spot TPU queue runs. The goal
is to make Jobman preserve state and queued resources when the controller is
restarted, a TPU is preempted, or the local disk gets tight.

## What Changed

### Atomic State Writes

Jobman now writes critical local state through `jobman/state.py` instead of
direct `write_text` or `OmegaConf.save` calls.

Covered files include:

- `jobs/.jobman/meta.json`
- `jobs/.jobman/cntr`
- job `config.yaml` snapshots
- `.job_status`
- queue `*_state.yaml`
- task metadata files
- prefix completion markers

Writes use a temp file, flush, `fsync`, and `os.replace`. Existing files get a
nearby `.bak` backup where useful.

Before overwriting state, Jobman checks free space on the target filesystem. The
default minimum is 1 GB. Override for tests or unusual machines with:

```bash
JOBMAN_MIN_FREE_BYTES=0 python3 -m unittest discover -s tests
```

If free space is too low, writes raise `DISK_FULL` behavior instead of partially
overwriting state.

Malformed JSON/YAML state is preserved as:

```text
<file>.corrupt-<timestamp>
```

Then Jobman attempts to restore from `<file>.bak`.

### Explicit Job Statuses

The status file now distinguishes more phases:

- `REQUESTING`: controller is actively requesting or polling a resource
- `QUEUED`: queued resource exists but TPU VM is not ready
- `READY`: TPU VM exists and is ready for setup/work
- `RUNNING_TASK`: a queue task is claimed and executing
- `RUNNING`: queue worker is alive and ready to claim/run tasks
- `PREEMPTED`: TPU was lost while a task was active
- `IDLE`: TPU exists but controller tmux is stopped
- `DEAD`: no active controller and no useful resource
- `PREFIX_FAIL`: required prefix setup failed
- `DISK_FULL`: local controller disk is too full to safely write state
- `CONFIG_ERROR`: reserved for invalid config state

`jobman list` now also inspects queued-resource state, so a provisioning queued
resource should show as `QUEUED` instead of misleadingly looking dead.

### Safer Queued-Resource Handling

Queued-resource creation is now conservative:

- If creation returns `ALREADY_EXISTS`, Jobman attaches to the existing queued
  resource and polls it.
- If a queued resource is `WAITING_FOR_RESOURCES`, `PROVISIONING`, or
  `ACCEPTED`, Jobman keeps polling instead of deleting/recreating it.
- Transient `UNKNOWN` queued-resource status is preserved and retried.
- Jobman no longer deletes a queued resource just because the TPU VM itself is
  not ready yet.

This is important for spot workloads where recreating resources can burn time,
lose queue position, or collide with existing queued-resource names.

### Refresh Without Releasing Tasks

New command:

```bash
jobman refresh JOB_ID...
```

This restarts the controller tmux loop without deleting TPU resources and
without releasing claimed queue tasks. It is useful after controller-side issues
like a tmux loop crash or local disk-full recovery.

Optional flags:

```bash
jobman refresh JOB_ID --force
jobman refresh JOB_ID --force-prefix
```

Use `jobman reboot` when you intentionally want the old stop/start behavior.
Use `jobman refresh` when the cloud resource should be preserved.

### Queue Validation And Repair

New read-only validation:

```bash
jobman queue config/pass64_v5p64_tasks.yaml --validate
```

It checks for:

- duplicate task IDs
- unresolved OmegaConf-style `${...}` in shell run blocks
- accidentally empty runtime variables such as `RUN_NAME=""`
- dangerous output roots such as `/home/rebecca/lmms_eval/`
- missing `RESUME_TOTAL_SHARDS` when `RESUME_SHARDED=1`
- pass@64 resume shard counts that do not match the current task defaults

`jobman queue` automatically runs this stale-claim repair before normal queue
operations and status display. It is quiet when nothing changes and prints a
short `Auto-repaired ...` message only when it releases stale entries.

Explicit verbose repair command:

```bash
jobman queue config/pass64_v5p64_tasks.yaml --repair
```

It removes stale `running` claims when the owning job is gone or has no active
tmux session. It records repaired entries in task history as `stale_cleanup`.

`jobman queue` also shows `Total Shards` for resumable tasks. This is parsed
from `RESUME_TOTAL_SHARDS` in the task `run:` block and represents the total
number of mini-shards the task must complete. It does not query GCS, so it is a
cheap total-work indicator rather than a live completed/remaining shard count.
When a task is running, the `Running Jobs` / `Currently Running` output shows
the real TPU resource from the job config plus the latest active shard seen in
the task log for each worker, for example
`000010@rebecca-pass64-v5p-64_3 w0:1608,w1:1577`.

Use `jobman queue <tasks.yaml> --shard-stats` to query GCS `_SUCCESS` markers
for resumable unfinished tasks and display live `Shard Progress` and
`Shards Left` columns. Completed tasks are treated as `total/total` from queue
state without a GCS query. This flag is intentionally opt-in because listing
large shard sets, especially MMMU Pro Vision, can take tens of seconds.
Unfinished shard counts are cached next to the queue config in
`<tasks>.shard_stats_cache.json`; the default TTL is 300 seconds. Use
`--shard-stats-ttl SECONDS` to tune freshness, `--shard-stats-ttl -1` to disable
cache reuse for unfinished tasks, or `--refresh-shard-stats` to force a fresh
GCS listing for the current command.

### Job Log Inspection

New command:

```bash
jobman logs JOB_ID
```

By default this shows the latest queue task log for worker 0. This is usually
the most useful view for TPU eval failures.

Show a specific worker:

```bash
jobman logs JOB_ID --worker 3
```

Show all worker logs for the job:

```bash
jobman logs JOB_ID --worker all
```

Restrict to one task ID:

```bash
jobman logs JOB_ID --task qwen3vl8b_thinking_realworldqa_pass64_native
```

Select a log family:

```bash
jobman logs JOB_ID --kind task
jobman logs JOB_ID --kind queue
jobman logs JOB_ID --kind job
jobman logs JOB_ID --kind all
```

Use `--lines N` to control the tail length.

### Failure Explanation

New command:

```bash
jobman why-failed JOB_ID
```

This summarizes the current `.job_status`, controller tmux state, latest task
metadata, worker exit codes, and recent job/queue/task logs. It looks for common
failure signatures:

- local disk full
- repeated SSH failure / TPU preemption
- GCloud terminal TPU state `PREEMPTED`
- connection closed/timeouts during SSH
- host key verification failure
- maintenance notification
- duplicate queued-resource creation
- required prefix failure
- remote command/setup non-zero exit

This is a heuristic triage command, not a replacement for reading the full log,
but it should point at the right file and likely class of failure quickly.

### Billing And Quota Profilers

`jobman billing` now requires explicit BigQuery billing export arguments instead
of using stale hardcoded project/date values:

```bash
jobman billing \
  --project vision-mix \
  --dataset billing \
  --billing-account 010E46-53DFEF-91A547 \
  --start 2026-06-01T00:00:00Z \
  --end 2026-06-17T00:00:00Z \
  --filter-project vision-mix \
  --output-csv /tmp/jobman_billing_summary.csv
```

Use `--table` instead of `--billing-account` if the billing export table has a
custom name.

`jobman quota` no longer imports `googleapiclient`, which avoided a local
`pyOpenSSL`/OpenSSL compatibility failure. It uses `gcloud ... --format=json`
instead:

```bash
jobman quota --project vision-mix --zone us-central1-a
```

Expected TPU quota display values are local hints. Override them when the Cloud
Console quota has changed:

```bash
jobman quota \
  --project vision-mix \
  --zone us-central1-a \
  --quota us-central1-a:v5p-preemptible=256
```

### Task Claim Provenance

Queue state now records the config used when a task is claimed:

- repo key
- repo URL
- branch
- workdir
- queue config path
- SHA256 hash of the rendered `run` block

This makes it easier to tell which version of a run block a job actually used
after queue YAML changes.

### Worker Exit Metadata

Per-task execution now resets retry/exit-code state at task boundaries. Worker
exit codes are recorded in task metadata when available, so one SSH failure does
not contaminate classification for the next task.

## Operational Notes

Run these after editing a queue:

```bash
cd /home/rebecca/repo/jobman
jobman queue config/pass64_v5p64_tasks.yaml --validate
python3 -m compileall jobman tests
python3 -m unittest discover -s tests
```

The current pass@64 queue config intentionally fails validation if the same task
IDs appear under multiple accelerator sections. Queue state is keyed by task ID,
so duplicated IDs are ambiguous unless those sections are never used together.

`tests/` is ignored by this repository's `.gitignore`; force-add tests if they
should be committed:

```bash
git add -f tests/test_state.py tests/test_queue.py tests/test_tpu.py
```

## Relevant Files

- `jobman/state.py`: atomic write, backup, disk-space, and recovery helpers
- `jobman/job.py`: explicit job status transitions and disk-full handling
- `jobman/jobman.py`: list/refresh behavior and metadata atomic writes
- `jobman/queue.py`: queue state recovery, task provenance, worker metadata
- `jobman/tpu.py`: queued-resource attach/poll behavior
- `jobman/cli.py`: `refresh`, `logs`, `why-failed`, `queue --validate`, and `queue --repair`
- `tests/test_state.py`: atomic write and recovery tests
- `tests/test_queue.py`: claim/retry/provenance tests
- `tests/test_tpu.py`: queued-resource lifecycle tests
