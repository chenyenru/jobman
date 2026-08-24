# Migrating legacy Jobman queues

Migration is explicit and read-only with respect to legacy YAML, state, logs,
controllers, and TPU resources:

```bash
jobman migrate OLD_WORKER.yaml OLD_TASKS.yaml \
  --output config/v4/my-queue \
  --retry-for 7d
```

The command:

1. creates a v4 `queue.yaml`;
2. writes each inline prefix as a bootstrap script;
3. writes every inline task command as `tasks/ID/run.sh`;
4. creates small task YAML files and a manifest;
5. imports unclaimed pending and terminal task state into the v4 SQLite store;
6. reports SHA-256 hashes of the untouched source files.

`--retry-for` is required because legacy attempt counts cannot be translated
honestly into elapsed time.

Migration stops before writing if a task has a running or external claim, if a
terminal state has no unambiguous outcome, or if the configuration uses
semantics v4 intentionally removed (`max_jobs` other than one, hidden tasks,
extra bucket mounts, direct TPU allocation, or non-required prefixes).

Review the generated scripts and validate the regional bucket before starting:

```bash
jobman queue start config/v4/my-queue/queue.yaml --foreground
```

Once the foreground check is clean, stop it and allow the next submission to
start the detached supervisor. Legacy jobs remain separate and should be
retired manually only after migrated state and workload output are verified.

Jobman v4 does not expose the old `run`, `resume`, or `delete` commands. Keep a
separate checkout and environment at the pre-v4 commit while legacy
controllers or TPU resources still need legacy management; do not point those
controllers at the v4 executable.

The legacy commands, configuration, architecture, and reliability behavior are
documented in the [Jobman v3 archive](docs/v3/INDEX.md).
