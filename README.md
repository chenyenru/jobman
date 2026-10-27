<h1 align="center">Jobman v4</h1>

<p align="center">
  <img src="figs/jobman_logo.png" alt="Jobman Logo" width="512"/>
</p>

Jobman v4 is a small, local task queue for Google Cloud TPU VMs. Its data model has three parts:

- A **task** describes source code and a script to run.
- A **queue** describes reusable TPU capacity, one regional bucket mount, and
  machine bootstrap scripts.
- A **job** is an immutable submission of a task to one queue or a compatible
  queue pool. Each retry is recorded as a separate attempt.

Jobman v4 intentionally does not manage Conda, Docker, evaluation shards,
billing reports, or application-level checkpointing. Put those policies in
bootstrap and task scripts where they can be tested with the workload.

Public model/checkpoint transport across regions is supported through
[Hugging Face transfers](docs/v4/huggingface-transfers.md), with dynamic latest-checkpoint
selection per training attempt and automatic worker staging for compatible queue pools.

## News

- **2025-01-05**: v3 release with comprehensive queue mode for managing experiment queues across multiple TPUs.
- **2025-08-28**: Added support for conda and venv as well as [unit tests](tests).
- **2025-08-22**: Added quota and storage [viewer](https://github.com/Zephyr271828/jobman/blob/jobman-v2/GET_STARTED.md#profiling-commands).
- **2026-08-03**: v4 dev updates.

## Documentation versions

The original Jobman documentation is preserved in the
[Jobman v3 archive](docs/v3/INDEX.md). This README documents the v4 interface.

Plans for new features are in [Jobman v4 roadmap](ROADMAP.md).

## Install

Python 3.9 or newer and these external commands are required:

- `gcloud` on the controller host and TPU workers
- `tmux` on the controller host
- `gcsfuse` on TPU workers; on Debian/Ubuntu images Jobman installs it from
  Google's signed package repository when it is missing

```bash
python -m pip install -e .
jobman --help
```

State and immutable job snapshots live in
`$XDG_STATE_HOME/jobman` or `~/.local/state/jobman`. Set
`JOBMAN_STATE_DIR` to override that location, primarily for tests.

Jobman prefixes durable job IDs, displayed task names, and generated TPU
resource names with `remote.user`. A name that already has that prefix is left
unchanged, so `alice-train` never becomes `alice-alice-train`.

## Quick start

The complete example is under [`examples/v4`](examples/v4). Its
[hands-on onboarding walkthrough](examples/v4/README.md) includes a zero-cloud
local rehearsal and a facilitator talk track before the live TPU steps.

`queue.yaml` defines capacity and storage:

```yaml
version: 4
name: v5p64-spot
capacity: 1
prepare_retries: 3
idle_timeout: 10m
tpu:
  zone: us-central1-a
  accelerator: v5p-64
  runtime_version: v2-alpha-tpuv5
  spot: true
storage:
  bucket: my-us-central1-bucket
  mount: /home/alice/bucket
remote:
  user: alice
  ssh_key: ~/.ssh/google_compute_engine
  files: []
environment: {}
bootstrap:
  - script: setup/environment.sh
    workers: all
```

Each task is a small YAML file beside its run script:

```yaml
version: 4
name: hello-tpu
retry_for: 24h
source:
  repo: https://github.com/example/workload.git
  ref: main
environment:
  MESSAGE: hello
run:
  script: run.sh
  args: []
  workers: [0]
```

Tasks that retain TPU capacity while a controller-host workload manages the
pod can add an optional `controller` component:

```yaml
controller:
  script: evaluate.sh
  args: []
  restart: on-failure       # never, on-failure, or always
  restart_delay: 30s
  max_restarts: null        # null retries for the lifetime of the remote task
```

The controller script is copied into the job's immutable input snapshot and
starts only after TPU provisioning and preparation have completed and the job
attempt is `RUNNING`. It receives the normal runtime environment plus
`JOBMAN_STATE_DIR` and `JOBMAN_SNAPSHOT_DIR`. Its output
is stored as `controller.log` in the attempt, so `jobman logs JOB_ID` shows it
alongside per-worker logs. `jobman status` reports the component's `PENDING`,
`RUNNING`, `RESTART_WAIT`, `SUCCEEDED`, `FAILED`, `STOPPED`, or `INTERRUPTED`
state.

The controller component does not decide the remote task's outcome. This is
useful for persistent capacity holds: a failed evaluation can restart without
ending the hold, while a successful evaluation can remain complete until the
hold is deliberately released. When the remote task ends, Jobman terminates
the controller process group before finishing the attempt.

Submit one task or a manifest:

```bash
jobman submit examples/v4/tasks/hello/task.yaml --queue examples/v4/queue.yaml
jobman submit examples/v4/manifest.yaml --queue examples/v4/queue.yaml
jobman status
jobman instance
jobman clean JOB_ID [JOB_ID ...]
jobman logs JOB_ID --follow
jobman cancel JOB_ID
jobman requeue JOB_ID
jobman queue status v5p64-spot
```

To let separate Spot queues race for the same work, repeat `--queue`:

```bash
jobman submit task.yaml \
  --queue queues/v5p64-central1-a.yaml \
  --queue queues/v5p64-central1-b.yaml
```

This creates one job, not one copy per queue. Eligible queues may request Spot
capacity for it concurrently, but only a prepared resource can claim the job.
Every supervisor uses the same SQLite transaction for that final claim, so only
one resource slot can own an attempt; losing capacity requests are cancelled or
reused for other queued work. If the winning TPU is preempted, the job returns
to `RETRY_WAIT`; when the backoff ends, the queues race again. Attempt history
records the actual resource used each time.

Eligible queues must have unique names and the same workload contract:
`remote.user`, TPU accelerator, runtime version and region, storage bucket and
mount, and queue environment. Zones within that region, projects, capacity,
resource names, bootstrap steps, and Spot vs. on-demand pricing may differ. Each
queue still independently validates that its bucket is in the TPU's exact region
before provisioning, so a pool cannot weaken storage locality. Queue claims and
retries use only Jobman's local SQLite state; they do not list, poll, or write
Cloud Storage objects.

All queues in a pool are supervised by the same Jobman controller host and
state directory. This feature does not turn the local SQLite database into a
cross-host scheduler.

For one experiment split across separate region-local jobs, the controller can
also maintain an explicit shard ledger with expiring claims and per-attempt TPU
provenance. See [Cross-region shard ledger](docs/control-board.md#cross-region-shard-ledger).

The same control board can combine continuously reconciled queue/cloud state
with configured historical UTC allocation windows:

```bash
jobman board availability
jobman board availability --live
```

This tracker is advisory and read-only; it never submits or cancels work. See
[TPU Control Board](docs/control-board.md) for profile configuration and JSON
output.

`jobman clean` archives terminal jobs so they no longer appear in the default
status view; it preserves their attempts, logs, and immutable input snapshots.
Use `jobman clean --all [--queue QUEUE]` for bulk cleanup and
`jobman status --all` to include archived jobs.

With registered experiments, `jobman status` and `jobman board` show active
experiments, measured workload progress, and current capacity requests grouped
by region and accelerator. Inactive experiments and old capacity-holder jobs
are hidden by default. `jobman board capacity` lists current request names,
including replacements; `jobman board --all` shows historical scheduler records.
`jobman board status --json` retains the full machine-readable snapshot.

Use `jobman status JOB_ID`, `jobman status --queue QUEUE`, or `jobman status
--all` for native job details. Without an experiment registry, `jobman status`
continues to show the native job table grouped by queue. Its counters partition
jobs into `correct` (`SUCCEEDED`), `running` (`RUNNING`), and `left` (remaining
states); these are scheduler counts, not measured training progress.
`jobman instance [--queue QUEUE]`
lists currently allocated TPU resource slots and the active job assigned to
each one. Add `--all` to include inactive, errored, and absent slots as well.

During capacity acquisition, the resource slot is `PROVISIONING` while Jobman
waits for a TPU VM and `PREPARING` while it verifies the bucket mount and runs
queue bootstrap steps. The job remains claimable so another eligible queue can
win first. Per-worker preparation runs in parallel, with a barrier between
mount, staged-file, and ordered bootstrap-step phases. The job changes to
`RUNNING` only after one prepared slot atomically claims it and starts an
attempt.

Submission starts the queue supervisor if needed. The queue provisions only
when runnable work exists, reuses healthy capacity, and deletes an idle TPU
after `idle_timeout`. To stop the idle TPU:

```bash
jobman queue stop v5p64-spot
```

To start the queue supervisor directly in your terminal instead of a detached background process, use `jobman queue start queue.yaml --foreground`.

## Manifests and dependencies

A manifest is a one-level list of task files. Dependencies may refer only to
IDs in that same manifest; recursive manifests and general cross-submission
DAGs are deliberately unsupported.

```yaml
version: 4
tasks:
  - id: smoke
    file: tasks/smoke/task.yaml
  - id: full
    file: tasks/full/task.yaml
    needs: [smoke]
```

If a prerequisite fails or is cancelled, its dependent tasks become `BLOCKED`.

## Retry and failure semantics

Every task must declare `retry_for` using `s`, `m`, `h`, or `d`. Note that the clock
starts when the scheduler first dispatches the job, *i.e.*, times spent in provisioning, execution, retry backoff, and
preemption recovery consume the budget.

A transient TPU cleanup error quarantines only the affected resource slot
(`ERROR` in `jobman instance`) and retries with backoff, without stopping the
queue's other slots. No job is assigned to that slot until both its TPU VM
and queued resource are confirmed absent. This also handles delete operations
aborted by failed TPU creation. Preparation-stage permission, bootstrap, and
remote-file errors are retried on the same allocated TPU up to
`prepare_retries` additional times, using exponential backoff without extending
the task's `retry_for` deadline. They fail closed after that bound; set
`prepare_retries: 0` for fail-on-first-error behavior. Unsuccessful cleanup
during queue shutdown remains an error.

During task failures or confirmed preemptions, Jobman uses exponential backoff from roughly
30 seconds to 10 minutes. No new attempt starts after the deadline, but running attempt won't be killed.

### Restarting a supervisor around existing holds

Normal `jobman queue start` retains its recovery semantics: active attempts are
marked indeterminate and non-absent TPU slots are reconciled through cleanup.
Do not use it after a controller reboot when existing TPU holds or externally
launched workloads must be preserved.

Use the queue's registered immutable snapshot and opt into adoption instead:

```bash
jobman queue start /path/from/jobman-queue-status/queue.yaml --adopt-existing
```

Adoption performs exact VM and queued-resource reads for every slot. Existing
resources are preserved and monitored using the independent worker-observation
receipt. Process, device-owner, incomplete, stale, and failed observations are
reported separately; unknown evidence fails closed and never authorizes cleanup
or a second workload. Absent, terminal, and unknown slots remain protected for explicit `recover-slot`
or workload-adapter handling; adoption never creates, deletes, releases, or
reruns capacity. Adopted slots are never deleted by supervisor failure cleanup.

### When a job `FAILED`

`RETRY_WAIT` means Jobman will create another attempt automatically while the queue supervisor is running and the task's `retry_for` deadline has not
expired. Check the job, its latest attempt log, and the queue supervisor with:

```bash
jobman status JOB_ID
jobman logs JOB_ID
jobman queue status QUEUE_NAME
```

`FAILED` is terminal. It indicates that the retry window expired or that Jobman
encountered a permanent error, such as invalid configuration or authorization.
After verifying that the original immutable task snapshot is still the workload
you want to run, it can be placed back on the same queue with a fresh retry
window:

```bash
jobman requeue JOB_ID
```

Only `FAILED`, `BLOCKED`, and `CANCELLED` jobs are requeueable. The command:

- retains the job ID, immutable input snapshot, attempt records, logs, and next
  attempt number;
- resets the retry clock so `retry_for` starts again on the next dispatch;
- returns jobs with unmet dependencies to `WAITING` and unarchives cleaned jobs;
- does not requeue active, already scheduled, or successful jobs; and
- does not start or repair a stopped or errored queue.

If the task snapshot itself must change, submit the corrected task instead. This
creates a new job ID and preserves the failed job unchanged:

```bash
jobman submit path/to/task.yaml --queue path/to/queue.yaml
```

- Jobman v4 preserves the failed job, attempts, and logs.
- Do not use `clean` to retry a job; `clean` only hides terminal jobs from the default status view.
- Requeue blocked dependents explicitly after requeueing their failed
  prerequisites; they remain `WAITING` until those prerequisites succeed.

While a remote command is running, Jobman polls the TPU control plane every 30
seconds. If the VM becomes terminal, Jobman stops the local `gcloud`/SSH process
group immediately so `gcloud`'s own reconnect loop cannot leave the attempt
stuck in `RUNNING`. It then applies the same state-aware classification used
when SSH exits on its own:

| Event                                                        | Classification  | Result                                        |
| --------------------------------------------------------------| -----------------| -----------------------------------------------|
| SSH fails and TPU is confirmed gone, suspended, or preempted | `PREEMPTED`     | Retry with replacement capacity               |
| SSH fails but TPU still exists—or its state is uncertain     | `INFRA_ERROR`   | Retry as transient infrastructure trouble     |
| Task exits nonzero while TPU remains healthy                 | `TASK_FAILED`   | Retry as a workload failure                   |
| Configuration, permission, bucket, or bootstrap error        | Permanent error | Job becomes terminal and queue enters `ERROR` |

In contrast, v3 will transition to `interrupted` state and keep retrying on a preempted instance.


## Storage safety

Before provisioning, Jobman reads bucket metadata and requires:

- `locationType: region`
- bucket `location` exactly equal to the region containing the TPU zone

Dual-region and multi-region buckets are rejected. On every worker, Jobman
also rejects an occupied mount path unless its source is the configured bucket
and verifies the source again after mounting.

## Runtime environment

Queue environment values are applied first and task values override them.
Values are literal YAML scalars; `${...}` is never interpolated by Jobman.
These variables are injected for each attempt and cannot be supplied by config:

- `JOB_ID`
- `ATTEMPT`
- `TPU_NAME`
- `TPU_ZONE`
- `TPU_WORKER_COUNT`
- `BUCKET_MOUNT`
- `JOBMAN_QUEUE_NAME`

Task and bootstrap paths resolve relative to their declaring YAML files. At submission, the task YAML and run script are copied into the immutable job
snapshot, so later edits do not change queued work.

## Legacy migration

See [MIGRATION.md](MIGRATION.md). Migration reads legacy files without
modifying them and never starts a queue or changes existing TPU resources.
