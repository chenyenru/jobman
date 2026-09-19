# Calibarn control board review

The board answers two separate questions: **what is the TPU doing?** and
**what owns its capacity?** A Jobman capacity holder is a reservation, not
proof that an experiment is executing. An idle device can still be reserved.

## Navigation and interaction

- **Experiments** opens on active experiments. Training uses optimizer steps;
  inference uses predictions. Counters retain their source timestamps and
  separate canonical totals from replicas. Completed experiments remain
  accessible through the status filter.
- **TPU fleet** exposes observed workload activity, reservation owner, location,
  progress, and source age. Resources needing verification remain distinct
  from verified idle resources. Capacity requests have their own tab.
- **Assignments** supports individual or bulk drafts, compatible experiment
  choices, a review step, and explicit confirmation. Queueing records a pending
  intent; it does not mean a workload has started. The scheduler still checks
  ownership, exact topology, region locality, runtime support and recovery.
- **Observation health** shows missing/error/stale sources independently of the
  browser connection. A successful browser refresh does not freshen TPU data.
- **TPU inspection** is reachable from fleet rows, assigned resources and run
  details. It shows source ages, worker counts, process/device evidence, run
  progress, bounded captured logs, and validated W&B run URLs. Resource and
  experiment filters are represented in the URL. Log search is local to the
  captured lines; pausing follow keeps the view stable while reading.

`Refresh recorded view` reads local observations. `Verify TPU now` performs an
explicit bounded read-only check of the selected TPU's exact cloud identity
and all supported workers. It never starts/stops workloads, changes claims,
installs SSH keys, accepts new host keys, or touches Cloud Storage. Missing
credentials, permissions, workers or unsupported ownership produce an explicit
unverified result. Verification of devices does not renew application counters.

## Evidence rules

`resource.availability`, `reservation`, and `worker_observation` are separate
API fields. `verified_idle` now requires fresh positive all-worker device
proof, fresh cloud readiness, and no workload or uncertain owner. Explicitly
associated capacity holds can coexist with verified idle devices. An inferred
holder name is insufficient to grant assignment authority.

The browser expires current resource/activity confidence at 120 seconds and
keeps the 300-second dispatcher decision window separate. Missing progress is
shown as not measured. Disconnects downgrade live confidence. A known full
completion is displayed as a final result without requiring a live TPU.

Receipts carry exact resource identity and individual observation times.
Failed or partial checks cannot refresh successful evidence; replacement
resources reject prior evidence. Workload adapters publish from their existing
probes as each worker responds. Read-only cloud reconciliation also persists
individual results immediately, so a slow fleet member does not delay every
other resource's update.

## Design references

The visual palette is an interpretation of Gundam Calibarn's pale armor,
graphite structure and iridescent shell accents: ivory/white surfaces, dark
slate text, ruby navigation accents, teal activity, violet training, amber
uncertainty, and a restrained rainbow edge. Reference:
[Gundam Calibarn official model](https://en.gundam-official.com/witch-from-mercury/mobile-suit/24/).

[Iris](https://github.com/marin-community/marin/tree/main/lib/iris) informed the
separation of workload and worker views and the navigation between them:

- [Router](https://github.com/marin-community/marin/blob/main/lib/iris/dashboard/src/router.ts)
  distinguishes jobs, tasks, workers, capacity and operational status.
- [WorkerDetail](https://github.com/marin-community/marin/blob/main/lib/iris/dashboard/src/components/controller/WorkerDetail.vue)
  makes task attempts, heartbeat age, resource use and worker logs inspectable.
- [LogViewer](https://github.com/marin-community/marin/blob/main/lib/iris/dashboard/src/components/shared/LogViewer.vue)
  informed scoped log search and the ability to pause following updates.
- [Task states](https://github.com/marin-community/marin/blob/main/lib/iris/docs/task-states.md)
  distinguish assignment intent from worker-reported execution. This board
  preserves that distinction and separately reports measured progress.

These are design adaptations, not an Iris migration. Its automatic worker
termination/preemption and cross-region bundle model do not fit this board's
training protection and region-local storage rules.

## Storage and remaining collection limits

Observation refresh, verification, log inspection and assignment drafts use
controller-local files/SQLite: **zero Cloud Storage Class A or Class B calls**.
Small receipts are replaced atomically locally; no GCS heartbeat writes or
object discovery were added. Receipts are diagnostic and are not durable
training checkpoints; existing workload checkpoint policy is unchanged.

The generic worker verifier has bounded topology/credential support and can
only classify processes it can identify safely. Application progress and W&B
metadata depend on the workload adapter's captured records. If a live
controller retains an old module in a long-running cycle, new receipt hooks
load on its next normal cycle. Stopping or replacing an active workload to
refresh telemetry is not an acceptable shortcut. See
[the freshness audit](control-board-freshness.md) for observed collector issues.

## Verification

Python tests cover resource identity, stale/future/partial probes, device
ownership, safe inspection/log handling, assignment conflicts and one logical
training job. `tools/verify_control_board.py` exercises desktop/mobile views,
real read-only inspection, filtered assignment drafting, confirmation,
disconnection and untrusted text. All browser assignment/probe POSTs are
intercepted, so acceptance testing cannot change live work.
