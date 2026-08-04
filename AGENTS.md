# AGENTS.md — Jobman v4

Jobman is a single-host controller for queued-resource Google Cloud TPU jobs.
The v4 runtime supports only Task, Queue, and Job.

## Durable rules

- Never start, stop, delete, or migrate live TPU resources during ordinary
  development or tests. Cloud tests must mock subprocess calls.
- User state is outside the repository under `~/.local/state/jobman` (or
  `JOBMAN_STATE_DIR`). Do not edit the SQLite database manually.
- Task YAML and scripts are snapshotted at submission. Queue configuration is
  identified by a content hash and cannot change under a running queue name.
- Bucket validation is fail-closed: only an exact regional match is accepted.
- `${...}` strings are literal. Do not introduce configuration interpolation.
- Application-specific resume, shard, environment-manager, and profiler logic
  belongs in workload scripts, not the scheduler.

## Development

```bash
cd /home/rebecca/repo/jobman
python -m pip install -e .
PYTHONPATH=. pytest -q
python -m jobman.cli --help
```

The test suite uses temporary state directories and must not invoke live
`gcloud`, `tmux`, or `gcsfuse` operations.
