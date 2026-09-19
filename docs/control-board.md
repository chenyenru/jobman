# TPU Control Board

The control board combines Jobman's recorded scheduler state with exact,
read-only Cloud TPU observations and a local experiment registry. It never
collapses these signals into one unqualified status.

Stable experiment definitions and placement constraints live in YAML. Mutable
lifecycle, job associations, workload heartbeats, and the explicit shard ledger
live in the local Jobman SQLite database. Marking an experiment complete does
not cancel, requeue, or otherwise change its workload or capacity-request jobs.

## Task-focused dashboard

The browser dashboard opens on experiment cards, not the fleet inventory.
Inference cards show predictions for each logical shard; hardware replicas are
labelled separately and never added to canonical progress. Training cards show
optimizer steps. Expand a card for shard placement and retained-prediction
details. The Calibarn navigation separates Experiments, TPU fleet, Assignments, and
Observation health. TPU rows open an inspection drawer with progress, captured
logs, W&B links and an explicit read-only device verification action.
See [the redesign review](control-board-redesign.md).

Activity labels describe evidence, not a scheduler's `RUNNING` flag:

- **Progress observed:** a recent, same-attempt counter increase with fresh
  matching workload evidence. Replica comparisons also require matching boot,
  phase, total, and chronological source observations.
- **Assigned workload active:** the assigned process is freshly verified to
  own TPU devices, but no new counter increase was observed.
- **Process present:** workload process evidence exists, but device ownership
  and advancement are not proven. A launcher or preparation phase is not
  inference/training activity.
- **Unverified:** stale, missing, uncertain, or mismatched workload evidence.
  Cloud READY, a capacity hold, and an external claim alone are insufficient.
- **Completed:** recorded completion; an active TPU is no longer required.

Counters have their own original observation time. A new process observation
cannot freshen an old count. Missing samples may show an explicitly historical
same-attempt counter; unknown progress is never invented as zero. Completed
counts are labelled final recorded results rather than stale running progress.
All displayed times are UTC. Failed browser refresh immediately downgrades
current activity and labels the retained view as disconnected/last-known.

The read-only snapshot API exposes `task_kind`, `activity`, `shard_details`,
per-counter freshness, and per-resource `workload_activity`. Set optional
registry `task_kind: inference` or `task_kind: training` for explicit units.
No browser interaction starts or stops workloads or accesses cloud storage.
`Verify TPU now` explicitly reads exact Cloud TPU metadata and kernel-local
worker/device evidence using existing SSH credentials. Ordinary refreshes use
only controller-local records.

## Safety model

Control-board query and reconciliation commands do not submit, cancel, requeue,
start, stop, reset, repair, create, or delete jobs, queues, TPU resources, or
workload claims. Lifecycle, association, heartbeat, and shard commands only
mutate controller-local SQLite state.

`board status`, `board idle`, `board mismatches`, and `board where` use
only local Jobman state unless `--live` is supplied. Live reconciliation uses
exact-name Cloud TPU VM and queued-resource describes and does not access GCS.

`board recommend` also validates exact bucket metadata. These are Class B
metadata reads. It never lists buckets, objects, or prefixes and reports the
operation count. It performs no artifact transfer or placement mutation.
The status, reconciliation, and recommendation subprocesses pass through a
fail-closed runtime allowlist of the two exact TPU describe forms and the exact
bucket-metadata describe form. The explicit per-TPU verification action below
has its own fixed, read-only worker inspection command.

## Registry

The default registry is:

```text
$JOBMAN_STATE_DIR/control-board.yaml
```

Set `JOBMAN_BOARD_REGISTRY` or pass `jobman board --registry PATH ...` to use
another file. See `examples/v4/control-board.yaml`.

Each experiment declares compatible accelerators, allowed regions, and the
already-staged regional artifact buckets. A region is ineligible when its
artifacts are not explicitly present in a non-empty `artifact_buckets` mapping.

Top-level `availability_profiles` attach historical UTC guidance to a TPU zone
and accelerator family. A profile can be `windowed`, `anytime`, or `avoid`:

```yaml
availability_profiles:
  - zone: us-east5-b
    accelerator_family: v6e
    mode: windowed
    recommended_utc_windows:
      - {start: "19:00", end: "02:00"}
    avoid_utc_windows:
      - {start: "04:00", end: "09:00"}
    historical_probe_success_percent: 6.2
    history_start: "2026-08-24"
    history_end: "2026-09-05"
```

Windows are half-open UTC intervals and may cross midnight. The board combines
the profile with cached queue, resource, cloud, and capacity-request states. It
reports `PREFERRED_WINDOW`, `WAIT_FOR_WINDOW`, `ANYTIME_IF_QUOTA`, `AVOID`,
`USE_READY_CAPACITY`, `QUEUE_ATTENTION`, or `UNTRACKED`; these are advisory
labels and never trigger a submission or other mutation. In particular,
`PREFERRED_WINDOW` does not assert that project quota is free. Historical
percentages are configuration, not live forecasts. Refresh them only after a
new audit-log analysis.

Top-level `ignored_queues` entries remain intact in Jobman's scheduler and
recovery database, but their queues, jobs, and slots are omitted from snapshots
and skipped by live reconciliation. This is the safe way to retire board
tracking without deleting operational history or touching TPU resources.

Every accessed bucket must be single-region and exactly match the TPU region.
Dual-region, multi-region, unknown, and mismatched buckets are rejected. The
control board contains no cross-region copy or rewrite path.

## Commands

Show the cached normalized board:

```bash
jobman board
jobman board status
jobman board status --json
```

The board also reads the controller-local `fleet-dispatch.json` receipt without
probing APIs or launching work. `jobman board status` shows dispatcher mode and
freshness; `jobman board where EXPERIMENT_ID` shows each assigned resource's
autostart decision and reason. Their `--json` forms expose `dispatcher` and
`assigned_resources[].autostart_state`, `autostart_reason`,
`autostart_freshness`, `autostart_observed_at`, and `autostart_adapter`.

Both the receipt and resource observation must be at most 300 seconds old, with
matching resource ID and TPU name. Missing, invalid, future-dated, stale, or
replaced-resource observations show `UNKNOWN` eligibility, never a current
autostart promise. A fresh `dry-run` dispatcher reports planned decisions, not
actual launches; `observe-only` permits observation and artifact retention but
does not launch work. Dispatcher observations do not replace cloud or workload
freshness and do not change resource ownership or verified-idle accounting.

Refresh exact cloud state before rendering:

```bash
jobman board status --live
jobman board reconcile
jobman board reconcile --queue QUEUE_NAME
```

Inspect verified state:

```bash
jobman board idle --live
jobman board mismatches --live
jobman board where EXPERIMENT_ID --live
jobman board availability
jobman board availability --live
jobman board availability --json
```

Manage local experiment state and associate existing jobs:

```bash
jobman board experiment complete EXPERIMENT_ID --note "results recorded"
jobman board experiment reopen EXPERIMENT_ID
jobman board experiment set-lifecycle EXPERIMENT_ID paused
jobman board experiment attach-job EXPERIMENT_ID JOB_ID --role workload
jobman board experiment attach-job EXPERIMENT_ID JOB_ID --role capacity-request
jobman board experiment detach-job EXPERIMENT_ID JOB_ID
```

The job roles are:

- `WORKLOAD`: an experiment attempt that determines workload status.
- `CAPACITY_REQUEST`: capacity that may remain requested after the experiment
  is completed; it is shown separately from experiments.
- `FINALIZER`: an auxiliary job retained in the experiment's job history but
  not used as its primary workload status.

Capacity requests are grouped by TPU region and accelerator type in both the
terminal and browser views. The JSON snapshot retains the flat
`capacity_requests` list and also exposes `capacity_request_groups` for grouped
consumers.

Older registry entries with `current_job_id` remain supported as an implicit
`WORKLOAD` association. Explicit associations take precedence.

Workload scripts can publish deterministic, local progress without scanning
log directories or writing Cloud Storage objects:

```bash
jobman board heartbeat EXPERIMENT_ID \
  --job JOB_ID \
  --phase evaluating \
  --completed 420 \
  --total 1000 \
  --detail "shard 3"
```

## Cross-region shard ledger

Use the shard ledger when an experiment has separate regional workload jobs and
each Spot instance can process independent shards. Attach every regional job to
one experiment as `WORKLOAD`, then register an explicit manifest:

```bash
jobman board experiment attach-job eval-2026 JOB_CENTRAL --role workload
jobman board experiment attach-job eval-2026 JOB_EAST --role workload

jobman shard init eval-2026 --manifest shard-ids.txt
```

`shard-ids.txt` contains one deterministic ID per non-empty line. Jobman does
not discover shards by listing a bucket or traversing a mount.

A controller-side workload associated with a running Jobman attempt claims and
reports work as follows:

```bash
jobman shard claim eval-2026 "$JOB_ID" --attempt "$ATTEMPT" --lease 10m
jobman shard heartbeat CLAIM_TOKEN --lease 10m
jobman shard complete CLAIM_TOKEN \
  --output gs://regional-results/eval-2026/0001/result.json \
  --checksum sha256:0123456789abcdef
```

`claim` returns JSON containing the shard ID and an opaque claim token. The
claim records provenance from Jobman's own running attempt: job, attempt,
resource, queue, TPU name, zone, region, and Spot/on-demand mode. The reporting
caller cannot replace that provenance with client-supplied values.

Claims use expiring leases. If a Spot instance disappears without completing a
shard, another attached workload job—even one in another region—can claim it
after lease expiry. A workload may release a failed shard immediately with
`jobman shard fail CLAIM_TOKEN --detail MESSAGE`; add `--terminal` only when the
shard itself must not be retried. Successful completion is idempotent when the
same token and metadata are submitted again. A stale token cannot overwrite a
newer claim or a completed shard.

Inspect aggregate state and immutable claim history with:

```bash
jobman shard status eval-2026
jobman shard status eval-2026 --json --history
```

The ledger tracks metadata only. It neither reads nor copies the reported
output. Cross-region execution is safe only when each regional workload already
has region-local access to its required inputs and writes to an appropriate
regional destination. The ledger does not authorize a cross-region Cloud
Storage copy.

Serve the cached read-only dashboard on the loopback interface:

```bash
jobman board serve --host 127.0.0.1 --port 8787
```

The dashboard exposes `GET /api/snapshot`,
`GET /api/experiments/EXPERIMENT_ID`,
`GET /api/experiments/EXPERIMENT_ID/shards`,
`GET /api/resources/RESOURCE_ID`, and `GET /healthz`. Browser refreshes
read only cached local state and never invoke live cloud reconciliation.
The snapshot's `availability` field contains the same tracker rows shown by
`jobman board availability`.

## Continuous reconciliation

Install the example user units to keep exact TPU observations fresh and run
the local dashboard:

```bash
mkdir -p ~/.config/systemd/user
cp examples/systemd/jobman-board-reconcile.service ~/.config/systemd/user/
cp examples/systemd/jobman-board-reconcile.timer ~/.config/systemd/user/
cp examples/systemd/jobman-board.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now jobman-board-reconcile.timer jobman-board.service
```

Reconciliation is protected by a local non-blocking process lock. Cloud
results are gathered concurrently and committed as one SQLite transaction, so
overlapping timers and partially persisted refreshes cannot produce a mixed
snapshot. The timer uses exact-name Cloud TPU describes and performs no GCS
operations.

Because availability-window state is calculated whenever a snapshot is built,
the existing reconciliation timer actively advances `OPEN`/`CLOSED` state and
refreshes the associated cloud/resource counts. No second daemon is required.

Recommend placement without submitting:

```bash
jobman board recommend EXPERIMENT_ID
jobman board recommend EXPERIMENT_ID --json
```

A placement candidate is either:

- `VERIFIED_WARM`: Jobman records an unassigned `READY` slot, the exact TPU
  VM is ready, and its queued resource is active in a fresh observation.
- `VERIFIED_COLD`: Jobman records an unassigned `ABSENT` slot and exact
  describes confirm that both resources are absent, so the queue may provision
  it after a separate authorized submission.

Unknown, stale, errored, assigned, mismatched, or non-local candidates are not
recommended.

## Freshness

Default thresholds are:

- fresh: less than 2 minutes;
- aging: 2 through 10 minutes;
- stale: more than 10 minutes;
- unknown: never verified or verification failed.

Only fresh observations can prove that a resource is idle or mismatched.

## Cloud Storage operation pattern

Routine status and TPU reconciliation:

```text
Class A: 0
Class B: 0
```

Placement recommendation:

```text
Class A: 0
Class B: one exact metadata read per unique required bucket
```

The implementation does not call object-list APIs, traverse GCS FUSE, or write
heartbeat, status, lease, shard, or `latest` objects to Cloud Storage. Shard
leases and history are local SQLite rows.

This classification follows Google Cloud's operation table: `storage.*.get`
is Class B, while bucket/object list operations and storage writes are Class A.

## TPU occupancy and observation evidence

The board separates **reservation** (capacity hold, workload claim, or experiment
assignment) from **availability** (observed worker/device occupancy). A running
capacity-hold job does not establish that training or inference is active. A
Cloud TPU `READY` observation and an empty Jobman slot do not establish that
workers or devices are idle.

Each resource and its experiment's `assigned_resources` copy expose:

- `reservation`: ownership kind, label, job/run/experiment IDs, and whether the
  capacity role is explicit. A name-inferred capacity hold is marked unconfirmed.
- `worker_observation`: positive worker state, original observation time,
  freshness, expected/observed worker counts, source, and a precise reason when
  the evidence is unusable.
- `availability`: `ACTIVE`, `IDLE`, `UNKNOWN`, `PROVISIONING`, or `UNAVAILABLE`,
  plus a reason, source, timestamp, and `can_assign`.

`ACTIVE` means fresh workload process or device-holder evidence; it does not
claim that optimizer steps or inference counters advanced. The existing
`workload_activity` and progress counters describe that separately. `IDLE`
requires fresh positive evidence from every expected worker. Reserved idle
capacity is labelled separately. `can_assign` and `verified_idle` additionally
require fresh error-free Cloud TPU readiness and no external or workload owner.
An explicitly associated `CAPACITY_REQUEST` job may hold a physically idle TPU;
a name alone cannot authorize its reassignment. These fields describe a
candidate for an assignment intent, never permission to release a claim or
launch a workload. Runtime adapters must still revalidate, safely quiesce any
verified inference holder, and fence ownership. Training is never preempted.

Worker observers may publish one controller-local
`board-worker-observations.json` receipt (schema version 1). Its `resources`
rows contain `resource_id`, the exact `resource_identity` captured before the
probe, `observed_at`, `workers_expected` from the exact TPU topology, and
`workers`. Each worker must contain its unique zero-based `index`, original
`observed_at`, nonempty `boot_id`, observed workload `processes`, `device_pids`,
and a boolean `device_idle` attestation. Empty process/device lists must come
from successful probes; missing observations and SSH errors must not become
empty lists. A failed probe publishes an `error` row to invalidate prior idle
evidence. Capacity-holder processes are excluded only when the adapter has
positively identified them as such.

The reader uses the oldest row/worker observation time, requires all expected
workers exactly once, rejects future timestamps and resource-generation or
configuration mismatches, and expires active/idle evidence after 120 seconds.
Refreshing the outer receipt does not freshen old worker observations. Missing
receipts report the specific missing observer, with no implicit cloud or SSH
probe while rendering. Fleet `observations` counts expose fresh, aging, stale,
and missing cloud/worker evidence so tracking failures are visible.

This receipt is replaced atomically on controller-local disk, performs no GCS
writes or listings, and is transient evidence rather than a recovery artifact.
Recovery checkpoints and durable experiment results remain in the workload
adapter's existing regional storage protocol.


The inspector's **Verify TPU now** action refreshes one selected resource on
demand. It validates exact cloud name, project, zone, accelerator, creation
identity, and all worker endpoints, probes every supported worker in parallel,
then revalidates the cloud and Jobman generation. The endpoint requires the
same local same-origin/CSRF protection as assignment review. Cloud describes
have 20-second timeouts and the worker wave has a 45-second timeout; supported
resources with at most 16 workers normally complete within 90 seconds.

Verification uses existing SSH credentials and host trust with noninteractive
plain SSH mode. It does not create/publish keys, accept untrusted host keys,
install software, or modify TPU workloads. Process and device checks read only
kernel-local `/proc` and `/dev` metadata. Failed device permissions, missing
expected devices, incomplete workers, unsupported topology, and unclassified
workload ownership remain unverified, with a reason in the verification result.
No Cloud Storage reads, writes, or listings are involved.

Unassociated capacity holds can also be confirmed from their current exact local
job snapshot. A strict static validator accepts only the audited harmless
checks and infinite echo/sleep grammar; dynamic shell commands, traps, unknown
substitutions, background work, and following workload commands are rejected.
The worker probe ignores that holder only after matching the hash of its actual
open script descriptor on a kernel-verified local filesystem, with stable
process identity. Explicit workload/finalizer associations override this proof.
This allows idle held capacity to become reviewable without trusting its task
name or preempting another workload.

## External recovery and replacement VMs

Persist approved Jobman resource IDs in recovery configuration, not physical
TPU names. A resource slot can receive a replacement VM after preemption, while
the old external attempt must retain its historical VM identity.

On every recovery pass, use `ExternalRuns.resolve_resources(resource_ids)` to
resolve only those approved slots to their current identity dictionaries.
Missing slots are omitted. Resolution is a local read: it neither provisions
capacity nor establishes readiness or device idleness. Verify the returned
project, zone, accelerator, cloud readiness and worker/device activity before
launch, then pass that same dictionary to
`claim(..., expected_identity=identity)`. The claim transaction rejects a
changed VM name, generation or queue configuration, including a replacement
that reuses a name. Refresh discovery and verification after that rejection.

Do not replace the historical identity on an old attempt, reuse its device
evidence for a replacement, or remove claim ownership checks. Workload-specific
checkpoint restore and minishard collection remain the adapter's responsibility.
