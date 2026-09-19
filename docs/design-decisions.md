# Jobman v4 design decisions

## DD-001: Keep reconciliation and discovery Class-A-free

### Status

Accepted.

### Context

Jobman coordinates preemptible TPU capacity across regions. Its local recorded
state can lag the actual TPU VM or queued-resource state, so placement needs
live reconciliation. Cloud Storage Class A operations are also a material cost
driver: object writes and bucket, prefix, and directory listings are Class A.
Cloud Storage FUSE directory traversal can translate ordinary filesystem
operations into object-list requests.

### Decision

- Reconcile TPU VMs and queued resources through exact-name, read-only TPU API
  describes. Store observations and freshness timestamps in Jobman's local
  durable state.
- Keep scheduler and workload heartbeats out of Cloud Storage.
- Keep cross-region shard manifests, leases, completion records, and attempt
  provenance in the controller's local SQLite database. Shards are registered
  explicitly and never discovered through a bucket or mount listing.
- Coordinate multi-queue job claims with one local SQLite `BEGIN IMMEDIATE`
  transaction. Eligible queue names are durable job metadata; no bucket object
  acts as a lease or scheduler lock.
- Never use bucket or prefix listings, recursive `gcsfuse` traversal, `find`,
  wildcard/glob discovery, or repeated directory scans for scheduling,
  monitoring, heartbeat, artifact discovery, or checkpoint discovery.
- Give durable artifacts deterministic immutable names. Discover them from an
  explicit manifest or local index, then use exact-object metadata reads when
  remote validation is required.
- Prefer create-once conditional writes. Do not repeatedly overwrite a shared
  `latest`, status, lease, or heartbeat object.
- Treat stat and list caches as secondary optimizations. A cold cache, cache
  miss, or refresh can still reach Cloud Storage; correctness and the Class A
  budget must not depend on a cache hit.
- Allow a bounded one-time listing only when no deterministic index exists and
  the caller explicitly accepts and records the expected operation count.

### Consequences

- Routine fleet polling and pre-dispatch verification create no Cloud Storage
  operations.
- Compatible Spot queues can take over a preempted job without duplicate
  execution: the attempt releases its database reservation before another
  queue can claim it.
- Separate region-local workload jobs can coordinate independent shards through
  expiring controller-side claims. This coordinates metadata only and never
  implies cross-region artifact access or transfer.
- Artifact publication still creates Class A writes, so checkpoint frequency
  must balance operation count against useful Spot-preemption recovery.
- Workloads need stable artifact identifiers and manifests instead of relying
  on directory enumeration.
- Region-local storage remains mandatory; cost reduction never permits
  cross-region Cloud Storage copies or weakens locality validation.
