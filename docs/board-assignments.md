# Interactive assignment requests

## Using the board

Open the **Assign workloads** section. Choose a target in a TPU row, or select
resource checkboxes and use **Experiment for selected TPUs → Set selected**.
The header checkbox selects only resources matching the current filter.
Selections and draft targets survive automatic refreshes.

Choose **Preview assignments**, review each target and warning, then
**Confirm and queue assignments**. Request history distinguishes pending,
blocked, and applied routing. Applied routing is not proof of a running job;
use the experiment's workload evidence for that. A bulk request applies all
its routing changes together or none. Unknown device evidence retries at a
bounded interval; unsupported adapters and known owners report blockers.
Completed experiments are disabled rather than silently rerun. Training experiments may have many pending candidate requests and zero active
placements. Only one placement per logical training job may be applied or active;
independent replicas use separate experiment identities. Bulk alternatives for
one training experiment are persisted as separate pending requests.

This first version uses dropdowns and checkboxes; drag-and-drop is not included.

The resource dropdowns and bulk selection queue a local assignment intent, not
a launch command. Preview reports incompatible topology/region, inactive
experiments, or known occupied resources as blocked. Stale observations and
unverified devices are warnings: the controller must obtain fresh cloud and
all-worker ownership evidence before applying a pending request.

`GET /api/assignments` supplies choices, recent request status and a server-session
CSRF token. `POST /api/assignments/preview` accepts `assignments`, an array of
`{resource_id, experiment_id}` objects (1–64 distinct resources). The returned
preview token expires after 120 seconds. `POST /api/assignments/apply` accepts
`preview_token`, rechecks resource identities, ownership and registry content,
then atomically persists a `PENDING` request. Tokens are single-use.

Writes require JSON, a matching Origin/Host and `X-CSRF-Token`. Mutable APIs
accept localhost, loopback, or the bound listener IP as Host; arbitrary proxy
hostnames are intentionally not trusted. The board denies framing. There is no
authentication layer: keep the listener private or behind an authenticated
proxy, preserving a trusted Host header. The token is not a substitute for
network access control.

The durable local manifest is `board-assignment-requests.json` under Jobman's
state root. All writers hold `board-assignment-requests.lock`; writes fsync the
file and directory before returning. No SQLite manual edits, cloud writes,
launches, or preemption occur in the HTTP handler. Active training and inference
owners cannot be displaced through this interface. The scheduler's existing
workload-specific preparation and launch checks remain mandatory.

## Marking an experiment complete

Each unfinished experiment card has **Mark complete**. The confirmation names
that experiment and explains the resource handoff. Confirming durably records
COMPLETED and removes it from the active filter. It remains visible under
**Completed** or **All statuses**, with its measured progress and run history.
Retries preserve the original completion timestamp. Pending bulk assignments
targeting that experiment are blocked as a whole.

The enabled fleet scheduler uses completion as durable release intent. All idle
TPUs with running, confirmed capacity holders become eligible for reassignment,
including the last TPU. Compatible active experiments with no usable allocation
are served first; remaining released capacity can expand shared inference.
Training retains its one-logical-job constraint. A completed priority or
recovery reservation no longer reserves otherwise idle hardware.

Completion never establishes device idleness or retires an existing owner.
Running/launching/unknown claims remain protected, and transfer requires fresh
cloud identity and all-worker idle proofs. Unavailable resources or resources
without compatible work remain pending; completed cards show how many
allocations await reassignment. No workload is stopped by the HTTP action.

`POST /api/experiments/{experiment_id}/complete` accepts `{}` with the same
Origin/Host and CSRF protection as assignments. It writes only controller-local
lifecycle/request state. Reallocation runs during the next enabled fleet cycle;
no TPU or GCS operations run in the HTTP handler.
