# Jobman v4 onboarding walkthrough

This walkthrough teaches the smallest useful Jobman workflow. By the end, you will

1. Understand the three core objects
2. Validate a two-task dependency graph locally
3. Submit one small live job, inspect it, and release the TPU safely.

- The local demo is safe to run on a laptop or controller VM. 
- The live section requests billable Google Cloud TPU spot instance.

## What you will learn

Jobman has three core objects:

- A **task** points to source code and a versioned run script.
- A **queue** describes reusable TPU capacity, storage, bootstrap, and remote
  access.
- A **job** is an immutable submission of a task to a queue. A retry creates a
  new attempt; it does not rewrite the submitted job.

The example dependency graph is:

```text
hello ──success──> full
  │                 │
  └─ failure ─────> BLOCKED
```

The relevant files are:

```text
examples/v4/
├── queue.yaml
├── manifest.yaml
├── setup/environment.sh
└── tasks/
    ├── hello/{task.yaml,run.sh}
    └── full/{task.yaml,run.sh}
```

Paths inside YAML are relative to the YAML file that declares them. Jobman
snapshots each task YAML and run script at submission, so edits made afterward
do not change already queued jobs.

## 1. Install and inspect

From the repository root:

```bash
python -m pip install -e .
jobman --help
jobman queue --help
```

Read these files before changing anything:

```bash
sed -n '1,200p' examples/v4/queue.yaml
sed -n '1,200p' examples/v4/manifest.yaml
sed -n '1,200p' examples/v4/tasks/hello/task.yaml
sed -n '1,200p' examples/v4/tasks/hello/run.sh
```

Notice that queue environment values are defaults and task environment values
override them. Jobman's injected runtime variables include `JOB_ID`, `ATTEMPT`,
`TPU_NAME`, `TPU_ZONE`, `TPU_WORKER_COUNT`, and `BUCKET_MOUNT`. Configuration
values such as `${NAME}` are literal; Jobman does not interpolate them.

## 2. Run the zero-cloud rehearsal

The rehearsal validates the queue, resolves the manifest, creates job records
and immutable snapshots in a temporary state directory, prints them, and then
removes that temporary directory. It does not call `gcloud`, `tmux`, or
`gcsfuse`.

```bash
python examples/v4/local_demo.py
```

Expected shape of the output:

```text
Validated configuration
  queue:       example-v5p16
  workers:     2
  submission:
    hello: hello-tpu (workers=[0], needs=-)
    full: full-example (workers=[0], needs=hello)

Created a temporary, local-only submission
  alice-j-...: QUEUED (run.sh, task.json, task.yaml)
  alice-j-...: WAITING (run.sh, task.json, task.yaml)

No cloud command was run; temporary state has been removed.
```

This demonstrates the important boundary: reading and locally snapshotting a
submission is not the same as `jobman submit`, which starts a queue supervisor
and may request TPU capacity.

## 3. Prepare a live demo

Work on a copy so the checked-in example stays reusable:

```bash
cp -R examples/v4 /tmp/jobman-v4-demo
```

Edit `/tmp/jobman-v4-demo/queue.yaml` and replace all placeholders:

- Choose a unique queue `name`.
- Set the approved TPU `zone`, `accelerator`, runtime version, and Spot policy.
- Use a bucket whose location is a single region exactly matching the TPU
  zone's region. Dual-region and multi-region buckets are rejected.
- Set the remote username, SSH key, and mount path.
- Review every bootstrap step; it must be idempotent.

Edit both task YAML files:

- Set `source.repo` to a repository every selected TPU worker can clone
  non-interactively.
- Pin `source.ref` to a reviewed commit SHA for reproducibility.
- Keep the first live demo on worker 0.
- Shorten neither `retry_for` nor `idle_timeout` without understanding the
  provisioning and retry behavior.

Re-run the local rehearsal against the edited copy:

```bash
python examples/v4/local_demo.py \
  /tmp/jobman-v4-demo/manifest.yaml \
  --queue /tmp/jobman-v4-demo/queue.yaml
```

Before submission, confirm the active Google Cloud identity/project and the
bucket location with your team's normal read-only checks. Stop if the bucket
region does not exactly match the TPU region.

## 4. Submit the smallest live job

This is the point where Jobman can request billable capacity. Obtain approval,
then submit only the `hello` task:

```bash
jobman submit /tmp/jobman-v4-demo/tasks/hello/task.yaml \
  --queue /tmp/jobman-v4-demo/queue.yaml
```

Copy the printed job ID into a shell variable:

```bash
DEMO_JOB_ID='<printed-job-id>'
```

Submission registers the queue, stores immutable input snapshots, and starts a
detached queue supervisor if one is not already running. The normal lifecycle
is:

```text
QUEUED → PROVISIONING → PREPARING → RUNNING → SUCCEEDED
              ▲                         │
              └──────── RETRY_WAIT <────┘
```

Watch it from a second terminal:

```bash
jobman status "$DEMO_JOB_ID"
jobman queue status
jobman logs "$DEMO_JOB_ID" --follow
```

`PROVISIONING` means Jobman is waiting for TPU capacity. `PREPARING` means the
TPU exists and Jobman is verifying storage and running bootstrap steps.
`RUNNING` begins only when an attempt starts.

The hello log should include the TPU name and attempt number. Those values were
injected by Jobman rather than hard-coded in the task.

## 5. Demonstrate a dependency

For a workload whose runtime is already installed on the worker, a task can
explicitly set `source: {mode: preinstalled}` instead of a Git repository and
ref. Jobman still snapshots and runs the task script, but does not clone or
remove source files. The script must validate the installed runtime, artifact
identity, device availability, and region before doing work. This mode does
not install missing code or grant access to private sources. Existing queue
supervisors must load a Jobman version supporting this mode before submission.

Only after the single-task run succeeds, submit the manifest:

```bash
jobman submit /tmp/jobman-v4-demo/manifest.yaml \
  --queue /tmp/jobman-v4-demo/queue.yaml
jobman status --queue '<queue-name>'
```

The `full` job remains `WAITING` until `hello` succeeds. If `hello` exhausts its
retry budget, `full` becomes `BLOCKED`. Manifest dependencies are local to that
one submission; Jobman does not create dependencies across separate submits.

## 6. Finish safely

Cleaning a terminal job only archives it from the default status view. It
preserves its attempts, logs, and immutable snapshots:

```bash
jobman clean "$DEMO_JOB_ID"
jobman status --all
```

Stopping a queue is different: it drains active work, deletes the queue's TPU
capacity, and stops the supervisor. Do this only when the TPU should actually
be released:

```bash
jobman queue stop '<queue-name>'
jobman queue status '<queue-name>'
```

Do not use `cancel` as a generic process kill. It applies to queued, waiting, or
retrying jobs. Do not stop a shared or production queue just to finish an
individual onboarding session.

## Production rule in this workspace

For the Qwen3-VL TPU workflow under `/home/rebecca`, Jobman should own a
persistent, trivial capacity-hold task. Launch training, evaluation, or setup
separately with the reviewed all-worker SSH/SCP workflow after a complete
source/checksum and regional-storage preflight.

Keep the hold `RUNNING` for the full TPU lifetime. A manual workload failure
must not finish the hold. Cancel the hold only after outputs/checkpoints are
finalized or when intentionally releasing the TPU. This protects the capacity
from Jobman's normal task/idle cleanup, but not from Spot preemption,
maintenance, queue preparation failure, or manual deletion.

## Troubleshooting map

| Symptom | First place to look | Likely class |
| --- | --- | --- |
| Queue is `ERROR` before provisioning | `jobman queue status` | invalid auth, config, or bucket region |
| Long `PROVISIONING` | queue status and supervisor log | capacity unavailable |
| Long `PREPARING` | queue resource/bootstrap logs | mount, remote file, or bootstrap failure |
| Task exits nonzero | `jobman logs JOB_ID` | workload failure; retry policy applies |
| SSH disappears | resource state plus job logs | preemption or infrastructure error |
| Dependent is `BLOCKED` | prerequisite status/error | prerequisite failed or was cancelled |

The durable state is under `$XDG_STATE_HOME/jobman` or
`~/.local/state/jobman`. Do not edit its SQLite database manually. For
foreground supervisor diagnosis, use:

```bash
jobman queue start /tmp/jobman-v4-demo/queue.yaml --foreground
```

Foreground start is a live queue operation; use it only after the same approval
and regional-storage checks as a normal submission.
