# Control board freshness audit

The board now distinguishes physical TPU occupancy, capacity reservation, and
experiment assignment. A scheduler capacity holder does not establish that
training or inference is active. Missing or unsuccessful worker observations
remain unknown and never authorize a takeover.

## Findings from the controller

- The cloud reconciliation timer was `active (elapsed)` with no next trigger;
  its last trigger was September 4, 2026. Consequently slots outside the fleet
  dispatcher's assigned inventory had no dependable cloud refresh path.
- Fleet dispatch cycles observed on September 7 took roughly 365–370 seconds.
  Cloud inventory is collected near the beginning, while the final dispatch
  receipt waits for all workload adapters. Many rows already exceeded the
  300-second dispatch eligibility lifetime when that receipt was published.
- The smaller historical observer deliberately skips OLMo and Geo3k experiments
  when their external controller has any run history. That observer therefore
  does not provide an independent fast update for current external runs.
- An empty YAML `assigned_resource_ids:` key had caused registry validation
  exceptions in the web service. The live registry had subsequently been
  corrected independently; the parser now also accepts null as an empty list.

## Changes

The reconciliation timer starts five seconds after activation, then runs again
30 seconds after each completed pass. Its service performs only the existing
exact-name TPU/queued-resource observations. The repaired timer was activated
without restarting the fleet dispatcher or touching any TPU workload. Its first
verified pass completed at 00:00:21 UTC on September 8: 117 resource slots, zero
Class A and zero Class B Cloud Storage operations.

Cloud reconciliation now also saves each completed describe immediately. The
previous full-fleet barrier withheld fast successful observations behind slow
or timed-out requests. Writes retain the captured resource-identity comparison
and monotonic timestamp guard. A subsequent pass was observed publishing 38 fresh
cloud rows while still running, demonstrating that the barrier was removed.
Failed refreshes preserve the prior observation's original timestamp while
attaching the new error.

`jobman.board_observations` accepts evidence from the existing SFT, RLVR, shared
inference, and canonical inference worker probes. It atomically merges a bounded
controller-local `board-worker-observations.json` receipt immediately as probes
finish, independently of the full fleet dispatch cycle. No additional SSH is
needed for these hooks. SFT adds a bounded root device-ownership check to its
existing worker SSH observation, with diagnostic fields separate from its
scheduling decisions.

The receipt includes the captured resource generation/configuration identity,
expected worker count, each worker's original timestamp, boot ID, process
presence/PIDs, and device PIDs. It omits commands, environment values, claim credentials, and
raw adapter contexts. Every worker must report fresh positive idleness for the
board to show that a held TPU is idle. A pending or failed probe immediately
invalidates the previous idle observation. Concurrent delayed responses cannot
replace a newer pending observation, and responses for replaced resources are
rejected.

Tests exercise publish-before-slow-probe behavior, incomplete barriers, original
timestamps, interrupted and out-of-order probes, replaced resources, secret stripping, invalid device
proofs, and registry null-list parsing. Existing adapter and SFT launcher tests
also run with mocked cloud/workload actions.

The explicit worker verifier also checks unused TPU capacity. Its process scan
recognizes only verified executable paths and harmless literal sleep commands.
A capacity script is ignored only when its open Bash script inode matches the
controller-approved harmless snapshot hash on a local filesystem. The enclosing
shell must match Jobman's exact wrapper grammar. Unknown binaries, arbitrary
shell commands, inaccessible ownership, incomplete worker responses, and
replaced TPU identities remain unverified.

## Practical limits

Adapter hooks cover only resources their workload adapters already inspect.
Unsupported topologies and unused resources require an explicit all-worker
observation; a capacity reservation alone remains insufficient. At 00:04 UTC on
September 8 the existing fleet-autostart process had held the controller lock
since 23:49:27. Competing dispatcher timer runs reported `LOCKED`. By 00:16 UTC
an ordinary fleet-dispatch process started at 00:08:48 had acquired the lock.
The normal adapter pipeline subsequently produced verified evidence without any
manual scheduling restart: eight workers on
`refresh-extra-east5b-v6e32-x2-20260905-r1:1` reported between 00:27:34 and 00:27:37
UTC. All eight supplied boot identities, empty process/device-owner lists, and
positive device idleness; the receipt matched the current TPU identity and the
reader classified that observation as idle. A second resource recorded an
eight-worker pending fence at 00:28:26, preserving uncertainty if that probe
failed or was interrupted. These observations came from the normal controller;
the separate live UI verification targeted a different TPU.

This verifies the producer integration, including the resource field names and
all-worker receipt shape. Long-running fleet cycles still age workload progress
and dispatch eligibility: the verified idle evidence correctly became unknown
after its 120-second lifetime rather than being presented indefinitely as safe
capacity. The
board preserves those original timestamps rather than extending a freshness
threshold to hide delays.

These changes write only bounded controller-local metadata. They introduce no
Cloud Storage operations, no object discovery, no transfers, and no change to
checkpoint durability or region placement. The local receipt is transient
observation evidence; durable training/inference results continue to use their
existing workload adapters.

## Follow-up: persistent unverified activity badges

The first redesign still tied experiment activity to the long dispatcher cycle.
A 120-second observation lifetime cannot stay current when the producing cycle
can take 20 minutes. Extending that lifetime would conceal the collection gap.

The independent `jobman-board-activity` timer now reads current, nonterminal
workload attempts without taking the dispatcher lock. It uses exact TPU
API metadata, existing trusted SSH credentials, process identities, and bounded
adapter-owned local logs/manifest files. Each completed run observation is
published immediately to `board-workload-observations.json`; the timer pauses
30 seconds after a pass. The workload observer cannot declare a TPU idle or
start, stop, retain, recover, reassign, or fence a workload.

The board explicitly opts into those display receipts. Scheduler snapshots use
their existing evidence by default; external run/claim records are never changed
by this observer. Failed probes retain the last measured counter with its
original timestamp, without retaining a current activity assertion. Progress
increases require matching run/resource identities, worker boot identities,
units, and counter totals.

Activity matching now resolves durable resource routing before evaluating a
claim. Current canonical attempts take precedence over historical attempts,
and a confirmed lost attempt shows `Waiting for recovery` even when its old
TPU is no longer assigned. Real assignment mismatches, failed checks, and stale
observations have distinct labels. Automatic-check ages appear on experiment
cards and in Observation health.

Observation supports the current SFT, Geo3k, and registered heldout-inference
adapters. An unsupported adapter or failed cloud/SSH request remains explicit;
that condition cannot be converted into idle or running merely to clear a badge.
The new path adds no Cloud Storage requests or writes, and no remote file writes.

The controller was also running roughly 30 cloud CLI processes concurrently.
Per-run CLI startup could exhaust the 20-second cloud lookup limit before SSH
began. The observer now uses bounded exact TPU REST requests with the configured
account’s existing credentials, avoiding repeated CLI startup. A live comparison
returned the same exact READY TPU identity in 0.239 seconds. Credentials are
neither printed nor rewritten; API failure still leaves activity unconfirmed.
