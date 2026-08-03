> **Archived Jobman v3 documentation.** This document describes the legacy
> implementation that predates Jobman v4. It is preserved for historical
> reference and may not match the current code. See the [archive index](INDEX.md).

---

# AGENTS.md

This repo is Jobman, a TPU job orchestration tool. Keep this file focused on
durable local facts and footguns for future agents working in this checkout.

## Repository Layout

- Jobman repo: `/home/rebecca/repo/jobman`
- Main package: `/home/rebecca/repo/jobman/jobman`
- Test worker config: `/home/rebecca/repo/jobman/config/test_jobman.yaml`
- Test queue config: `/home/rebecca/repo/jobman/config/test_jobman_tasks.yaml`
- Queue state file: `/home/rebecca/repo/jobman/config/test_jobman_tasks_state.yaml`
- Job metadata/logs: `/home/rebecca/repo/jobman/jobs`
- Eval repo used by test tasks: `/home/rebecca/repo/tpu-vero-eval`

## Install Notes

Install from the repo root:

```bash
cd /home/rebecca/repo/jobman
python3 -m pip install --user --upgrade pip setuptools wheel
python3 -m pip install --user -e .
export PATH="$HOME/.local/bin:$PATH"
jobman --help
```

`pyproject.toml` needs a modern setuptools build backend for editable install.
If `pip install -e .` reports a missing `build_editable` hook, check that the
`[build-system]` stanza is still present.

## Current Test Config

`config/test_jobman.yaml` is a queue-mode worker config for Rebecca's TPU eval
workflow.

- TPU: `v5p-16`, `us-central1-a`, queued resources, spot.
- Bucket: `rebecca_central1`, mounted at `/home/rebecca/bucket`.
- Queue file: `/home/rebecca/repo/jobman/config/test_jobman_tasks.yaml`.
- Job tasks should normally run on worker 0 because
  `tpu-vero-eval/examples/eval_qwen3vl_tpu.sh` fans out to all TPU workers
  itself.
- `test_jobman_tasks.yaml` currently has an empty `v5p-16.tasks` list. Add
  smoke tasks or eval tasks there.

Useful smoke commands:

```bash
cd /home/rebecca/repo/jobman
jobman queue config/test_jobman_tasks.yaml
jobman create config/test_jobman.yaml
jobman list
tail -f jobs/rebecca/<JOB_ID>/logs/job.log
jobman run <JOB_ID>
```

## Eval Environment Prefix

The test config does not use Jobman's simple `venv:` module. The Qwen/Vero TPU
eval environment is more specialized than a single requirements file.

Instead, `job.queue.prefix` has a required all-worker prefix:

```text
ensure-qwen3vl-eval-venv
```

It checks or bootstraps:

```text
/home/rebecca/.venvs/qwen3vl-grpo-vllm
```

It installs `uv` if missing, clones helper repos if missing, runs
`vlm-tpu/scripts/setup_env.sh` in per-worker mode, layers `lmms_eval` extras,
and verifies imports for `jax`, `vllm`, and `lmms_eval`.

The helper repos use a dedicated passphrase-less `~/.ssh/jobman_github` key. The prefix
should seed `github.com` in `~/.ssh/known_hosts` before SSH cloning; otherwise
fresh TPU workers fail non-interactively with `Host key verification failed`.
The GitHub key must be its own `ssh.identities` entry; putting a `Host
github.com` block inside the Google SSH identity's `config_entry` does not copy
the GitHub private key to workers.
Do not switch private repo clones to plain HTTPS unless a token-based auth path
is also configured, because GitHub will prompt for a username and the prefix
will fail with `could not read Username for 'https://github.com'`.

## Local Model Staging

The second required all-worker prefix is:

```text
stage-models-local-ssd
```

On the current `v5p-16` test TPU, there is no `/mnt/disks/localssd` mount.
In that case the prefix should skip successfully and task model env vars should
point at `/home/rebecca/bucket/models`.

When local SSD exists, it stages only these model directories from
`gs://rebecca_central1/models` to:

```text
/mnt/disks/localssd/models
```

Models:

```text
Qwen3-VL-8B-Instruct
Qwen3-VL-8B-Thinking
Vero-Qwen3I-8B
Vero-Qwen3T-8B
```

`LMMS_EVAL_HF_TOKENIZER` currently points at the staged
`Qwen3-VL-8B-Instruct` directory. Do not add a separate `Qwen3-8B` staging step
unless a task specifically needs that plain tokenizer path.

## Queue Schema

This Jobman version expects grouped queue configs:

```yaml
repos:
  tpu_vero_eval: https://github.com/zlab-princeton/tpu-vero-eval.git

defaults:
  repo: tpu_vero_eval
  branch: main
  workdir: repo/tpu-vero-eval
  zone: us-central1-a
  max_jobs: 1
  max_retries: 3

accelerators:
  v5p-16:
    tasks:
      - id: smoke-env
        workers: [0]
        run: |
          echo "$TPU_NAME"
```

Do not use the older flat `tasks:` format from stale docs unless you first
verify parser support in `jobman/queue.py`.

Queue command options supported by the current CLI:

```bash
jobman queue <tasks.yaml>
jobman queue <tasks.yaml> --reset <task_id>
jobman queue <tasks.yaml> --reset-all
jobman queue <tasks.yaml> --reset-failed
jobman queue <tasks.yaml> --prioritize <task_id>
jobman queue <tasks.yaml> --task <task_id>
jobman queue <tasks.yaml> --cleanup
jobman queue <tasks.yaml> --done
```

There is no `--show-all`, no `--reset-pattern`, and `--done` is a display flag,
not `--done <task_id>`.

## Important Footguns

- Prefix `run:` blocks commonly contain shell variables like `${VENV}`.
  Jobman must not resolve prefix scripts as OmegaConf interpolations. Keep
  `resolve=False` for prefix conversion in `jobman/job.py`, and avoid resolving
  the whole config in `jobman/jobman.py`.
- Queue task `run:` blocks may intentionally contain shell variables like
  `$run_name`, `$NUM_HOSTS`, `$TP`, `$CHIPS_PER_PROCESS_BOUNDS`, and model env
  vars such as `$QWEN_INSTRUCT_MODEL`. Preserve these as shell variables when
  editing YAML. In June 2026, an edit to
  `config/pass64_v5p64_tasks.yaml` accidentally expanded those values at edit
  time while removing OmegaConf-style `${...}` interpolation. The broken tasks
  launched with empty values:

  ```bash
  RUN_NAME=""
  MODEL_PATH=""
  NUM_HOSTS=""
  TP=""
  CHIPS_PER_PROCESS_BOUNDS=""
  LOCAL_OUTPUT="/home/rebecca/lmms_eval/"
  GCS_OUTPUT="gs://rebecca_central1/lmms_eval/"
  ```

  That caused all 20 v5p-64 pass@64 tasks to fail quickly. The fix was
  committed as `b7809e5 Fix pass64 queue runtime variables`, restoring literal
  shell references such as `RUN_NAME="$run_name"`,
  `MODEL_PATH="$QWEN_INSTRUCT_MODEL"`, and
  `LOCAL_OUTPUT="/home/rebecca/lmms_eval/$run_name"`.
- `jobman create` auto-suffixes queue workers with `worker_num`. It should
  resolve only `cfg.tpu.name` for the base name.
- Profiler imports can drag in `googleapiclient` / `oauth2client` / `OpenSSL`
  and crash unrelated commands. Keep profiler imports lazy in `jobman/cli.py`.
- Worker count inference is accelerator-family specific. `v5p-*` has 8
  chips/worker, so `v5p-16` has 2 workers and `v5p-32` has 4 workers. `v5e-*`
  has 4 chips/worker. If GCloud says worker indexes are only `[0, 1]`, do not
  keep retrying workers 2 and 3.
- The repository's `.git` file points to a submodule-style path that may not
  exist from this checkout, so `git -C /home/rebecca/repo/jobman status` can
  fail. Use direct file inspection if git metadata is broken.
- Never delete `jobs/`, queue state files, or TPU resources unless the user
  explicitly asks. `jobman clean` is destructive.

## Debugging

Foreground run:

```bash
jobman run <JOB_ID>
```

Logs:

```text
jobs/rebecca/<JOB_ID>/logs/job.log
jobs/rebecca/<JOB_ID>/logs/queue_worker_<N>.log
jobs/tasks/<task_id>/run_<N>_job<JOB_ID>_worker_<N>.log
```

Useful commands:

```bash
jobman list
jobman queue config/test_jobman_tasks.yaml
jobman queue config/test_jobman_tasks.yaml --cleanup
jobman reboot <JOB_ID> --force-prefix
jobman reboot <JOB_ID> --force
```

If a queue worker is not claiming a task, check accelerator and zone matching:
the worker's `tpu.accelerator` and `tpu.zone` must match the task group and
task/default zone in the queue config.

For the v5p-64 pass@64 queue specifically, use:

```bash
jobman queue /home/rebecca/repo/jobman/config/pass64_v5p64_tasks.yaml
jobman queue /home/rebecca/repo/jobman/config/pass64_v5p64_tasks.yaml --reset-failed
```

As of June 16, 2026, `config/pass64_v5p64_tasks.yaml` uses launcher-level spot
resume rather than hundreds of separate Jobman task ids. The 20 task ids are
stable and each `run:` block sets `task_id="<id>"`, `run_name="$task_id"`,
`RESUME_SHARDED=1`, and a task-specific `RESUME_TOTAL_SHARDS`. The launcher in
`/home/rebecca/repo/tpu-vero-eval/examples/eval_qwen3vl_tpu.sh` writes shard
directories like `shard-0007/`, uploads each shard to GCS immediately, and writes
`_SUCCESS` last. A retry skips any shard whose GCS `_SUCCESS` exists and
recomputes missing/incomplete shards.

Shard counts:

```text
mmmu_pro_vision: 2048
cv_bench: 128
chartqa: 256
realworldqa: 256
vstar_bench: 64
```

The queue `max_retries` is intentionally high (`100`) because spot/preemptible
TPUs may die repeatedly. Completion means all expected GCS `_SUCCESS` markers
exist and `merge_shards.py` succeeds; a shard directory without `_SUCCESS` is not
considered complete.

Before resetting failed tasks, stop stale polling sessions that point at
suspended/dead queued resources. In the June 2026 incident, stale sessions
`000004` and `000006` immediately consumed retries after a reset, while healthy
job `000007` on `rebecca-pass64-v5p-64_4` successfully launched the corrected
run.

`jobman queue` can misreport a running task as pending when `jobman list` thinks
the worker is stopped/dead. Check the raw state file and task logs:

```bash
sed -n '1,80p' /home/rebecca/repo/jobman/config/pass64_v5p64_tasks_state.yaml
tail -n 80 /home/rebecca/repo/jobman/jobs/rebecca/<JOB_ID>/logs/queue.log
tail -n 80 /home/rebecca/repo/jobman/jobs/tasks/<task_id>/run_<N>_job<JOB_ID>_worker_0.log
```

Confirm real remote eval work with:

```bash
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" --worker=all \
  --command="bash -lc 'ps -eo pid,ppid,etime,stat,cmd | grep -E \"lmms_eval|accelerate|python\" | grep -v grep'"
```
