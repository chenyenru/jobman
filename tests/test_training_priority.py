from dataclasses import replace
from unittest.mock import Mock

from jobman.training_priority import Candidate, Demand, advance, candidates

D = Demand('train', 'v6e-8', frozenset({'us-east5'}), True, True)
I = Candidate('idle', 'v6e-8', 'us-east5', True, True, 'idle')
E = Candidate('eval', 'v6e-8', 'us-east5', True, True, 'inference', 'token', True)


def test_idle_before_inference():
    assert candidates(D, [E, I]) == [I, E]


def test_exact_topology_region_and_ownership():
    bad = [replace(E, accelerator='v6e-32'), replace(E, region='asia-northeast1'),
           replace(E, owner_kind='training'), replace(E, owner_kind='unknown'),
           replace(E, resumable=False), replace(E, identity_verified=False),
           replace(E, ready=False), replace(E, owner_token=None)]
    assert candidates(D, bad) == []


def test_never_restart_ambiguous_or_unrecoverable_training():
    for d in [replace(D, failed_confirmed=False), replace(D, checkpoint_verified=False),
              replace(D, active_owner=True)]:
        a = Mock()
        assert advance(d, E, a) == 'BLOCKED_POLICY'
        assert not a.mock_calls


def test_no_quiesce_before_durability():
    a = Mock(); a.drain.return_value = None
    assert advance(D, E, a) == 'DRAINING'
    a.quiesce.assert_not_called(); a.commit_handoff.assert_not_called()


def test_no_claim_without_all_worker_idle():
    a = Mock(); a.all_workers_idle.return_value = False
    assert advance(D, E, a) == 'WAITING_FOR_IDLE'
    a.commit_handoff.assert_not_called()


def test_revalidate_after_drain():
    a = Mock(); a.revalidate.side_effect = [True, False]
    assert advance(D, E, a) == 'BLOCKED_IDENTITY'
    a.quiesce.assert_not_called()


def test_claim_race_fails_closed():
    a = Mock(); a.commit_handoff.return_value = None
    assert advance(D, I, a) == 'BLOCKED_CLAIM'
    a.restore_and_launch.assert_not_called()


def test_success_order():
    a = Mock()
    assert advance(D, E, a) == 'LAUNCH_REQUESTED'
    assert [c[0] for c in a.mock_calls] == [
        'revalidate', 'drain', 'verify_drain', 'revalidate', 'quiesce',
        'all_workers_idle', 'commit_handoff', 'restore_and_launch']
