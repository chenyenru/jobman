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
  It runs on each TPU worker during preparation (`bucket_region_check_script`);
  the controller host makes no Cloud Storage calls.
- Live TPU/queued-resource reconciliation and workload heartbeats must not use
  Cloud Storage. Keep them in the TPU API and Jobman's local durable state.
- Jobman control paths must not discover work or state with bucket/prefix
  listings, recursive `gcsfuse` traversal, `find`, wildcard/glob scans, or
  repeated directory reads. Use deterministic object names, explicit manifests,
  and exact metadata lookups. `gcsfuse` list caching does not make a
  listing-dependent control path acceptable because cache fills and misses can
  still incur Class A operations.
- `${...}` strings are literal. Do not introduce configuration interpolation.
- Application-specific resume, shard, environment-manager, and profiler logic
  belongs in workload scripts, not the scheduler.
- External recovery adapters must persist approved resource IDs, not VM names.
  Resolve current targets with `ExternalRuns.resolve_resources` on every pass;
  verify readiness/idleness and claim with the returned `expected_identity`.
  Preserve historical attempt identities when a slot gets a replacement VM.

## Development

```bash
cd /home/rebecca/repo/jobman
python -m pip install -e .
PYTHONPATH=. pytest -q
python -m jobman.cli --help
```

The test suite uses temporary state directories and must not invoke live
`gcloud`, `tmux`, or `gcsfuse` operations.
