"""Operator completion is durable local intent, never proof of device idleness."""
from jobman.board_assignments import request_lock, read_requests, write_requests


def complete_experiment(database, registry, experiment_id):
    if not any(e.id == experiment_id for e in registry.experiments):
        raise ValueError('Unknown experiment')
    # Serialize with assignment intake/commit. The lifecycle transaction also
    # prevents subsequent external shard claims for this experiment.
    with request_lock(database.root):
        previous = database.experiment_states().get(experiment_id)
        already_completed = previous is not None and previous['lifecycle'] == 'COMPLETED'
        if not already_completed:
            database.set_experiment_lifecycle(
                experiment_id, 'COMPLETED',
                note='Marked complete from the control board; idle held TPUs pending automatic reassignment.')
        requests = read_requests(database.root)
        changed = False
        for request in requests['requests']:
            if request['status'] == 'PENDING' and any(
                    entry['experiment_id'] == experiment_id for entry in request['assignments']):
                # Bulk requests are atomic; do not silently apply a subset.
                request.update(status='BLOCKED', reason='Target experiment was marked complete; review remaining assignments.')
                changed = True
        if changed:
            write_requests(database.root, requests)
        state = database.experiment_states()[experiment_id]
    return dict(experiment_id=experiment_id, lifecycle='COMPLETED',
                completed_at=state['completed_at'], already_completed=already_completed,
                message='Experiment marked complete. Idle held TPUs will be reassigned to compatible active experiments. '
                        'Running or unverified workload owners remain protected; unavailable capacity waits for verification.')
