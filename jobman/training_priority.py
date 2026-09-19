"""Workload-neutral, fail-closed training recovery takeover protocol.

The caller serializes scheduling and supplies an adapter that validates exact
identities and persists transition receipts. No cloud or storage operations live
in the scheduling policy itself.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Demand:
    experiment_id: str
    accelerator: str
    allowed_regions: frozenset[str]
    failed_confirmed: bool
    checkpoint_verified: bool
    active_owner: bool = False


@dataclass(frozen=True)
class Candidate:
    resource_id: str
    accelerator: str
    region: str
    ready: bool
    identity_verified: bool
    owner_kind: str  # idle, inference, training, unknown
    owner_token: str | None = None
    resumable: bool = False


def candidates(demand, resources):
    if (not demand.failed_confirmed or not demand.checkpoint_verified
            or demand.active_owner):
        return []
    eligible = [r for r in resources
                if r.ready and r.identity_verified
                and r.accelerator == demand.accelerator
                and r.region in demand.allowed_regions
                and ((r.owner_kind == 'idle' and r.owner_token is None)
                     or (r.owner_kind == 'inference' and r.owner_token
                         and r.resumable))]
    return sorted(eligible, key=lambda r: (r.owner_kind != 'idle', r.resource_id))


def advance(demand, resource, adapter):
    """Advance one persisted handoff without treating a timeout as absence.

    All adapter methods must be idempotent and bound to the demand/resource/
    owner identities. drain returns only after results are durably committed;
    quiesce requests cooperative exit, never force-kills an arbitrary process.
    commit_handoff atomically fences ownership and leaves inference pending.
    restore_and_launch must validate the checkpoint again under its claim.
    """
    if resource not in candidates(demand, [resource]):
        return 'BLOCKED_POLICY'
    if not adapter.revalidate(demand, resource):
        return 'BLOCKED_IDENTITY'
    if resource.owner_kind == 'inference':
        receipt = adapter.drain(demand, resource)
        if not receipt or not adapter.verify_drain(demand, resource, receipt):
            return 'DRAINING'
        if not adapter.revalidate(demand, resource):
            return 'BLOCKED_IDENTITY'
        adapter.quiesce(demand, resource, receipt)
    if not adapter.all_workers_idle(demand, resource):
        return 'WAITING_FOR_IDLE'
    claim = adapter.commit_handoff(demand, resource)
    if not claim:
        return 'BLOCKED_CLAIM'
    adapter.restore_and_launch(demand, resource, claim)
    return 'LAUNCH_REQUESTED'
