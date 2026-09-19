"""Compact terminal views; never change scheduling or lifecycle state."""
from collections import Counter, defaultdict
import math
import click


def age(stamp, now):
    if type(stamp) not in (int, float) or not math.isfinite(stamp) or not 0 < stamp <= now:
        return 'time unknown'
    seconds = int(now - stamp)
    if seconds < 60:
        return f'{seconds}s ago'
    if seconds < 3600:
        return f'{seconds // 60}m ago'
    return f'{seconds // 3600}h ago'


def capacity_state(row, now):
    stamp = row.get('observed_at')
    if (row.get('freshness') != 'fresh' or type(stamp) not in (int, float)
            or not math.isfinite(stamp) or not 0 < stamp <= now or now - stamp >= 120):
        return 'unverified'
    if row.get('reason') or row.get('action') == 'blocked':
        return 'blocked'
    return {'ACTIVE': 'granted', 'READY': 'granted', 'WAITING_FOR_RESOURCES': 'waiting',
            'ACCEPTED': 'waiting', 'CREATING': 'provisioning', 'PROVISIONING': 'provisioning',
            'NOT_FOUND': 'absent'}.get(row.get('cloud_state'), 'unverified')


def emit_fleet(snapshot, table):
    """Show existing TPU VMs independently of recovery requests."""
    now = snapshot['generated_at']
    rows = []
    for resource in snapshot.get('resources', []):
        state = resource.get('vm_state', 'UNKNOWN')
        if state in ('NOT_FOUND', 'UNKNOWN'):
            continue
        stamp = resource.get('cloud_observed_at')
        fresh = (resource.get('cloud_freshness') == 'fresh'
                 and not resource.get('cloud_error')
                 and type(stamp) in (int, float) and math.isfinite(stamp)
                 and 0 < stamp <= now and now - stamp < 120)
        cloud = state if fresh else f'Unverified (last {state})'
        workload = (resource.get('availability') or {}).get('label') or 'Idleness unverified'
        if not fresh:
            workload = 'Unverified'
        rows.append((resource.get('resource_id', '?'),
                     f"{resource.get('region') or '?'} / {resource.get('accelerator') or '?'}",
                     cloud, workload, age(stamp, now)))
    click.echo(click.style(f'TPU fleet · {len(rows)} observed VMs', bold=True))
    table(('TPU SLOT', 'REGION / TYPE', 'CLOUD', 'AVAILABILITY', 'CHECKED'),
          sorted(rows), flexible=(0, 3), minimums=(25, 20, 10, 20, 10))
    click.echo('READY means provisioned; availability requires worker/device evidence.')


def emit_overview(snapshot, table):
    now = snapshot['generated_at']
    experiments = [e for e in snapshot['experiments'] if e.get('lifecycle', 'ACTIVE') == 'ACTIVE']
    click.echo(click.style(f'Jobman · {len(experiments)} active experiments', bold=True))
    for experiment in experiments:
        activity = experiment.get('activity') or {}
        progress = experiment.get('progress') or {}
        click.echo('\n' + click.style(experiment.get('title') or experiment['experiment_id'], bold=True))
        click.echo('  ' + experiment['experiment_id'])
        measured = progress.get('completed')
        counter = 'progress unmeasured' if measured is None else (
            f"last measured {measured}/{progress.get('total') or '?'} "
            f"{progress.get('unit') or 'steps'} · {age(progress.get('observed_at'), now)}")
        click.echo(f"  {activity.get('label') or 'Unverified'} · {counter}")
        if experiment.get('resource_id'):
            click.echo('  TPU slot: ' + experiment['resource_id'])
        if activity.get('reason'):
            click.echo('  ' + activity['reason'])
    if not experiments:
        click.echo('No active experiments.')
    click.echo()
    emit_fleet(snapshot, table)
    capacity = snapshot.get('capacity_status')
    click.echo()
    if capacity is None:
        click.echo('Current capacity recovery feed is not configured; use jobman board --all for scheduler records.')
    elif capacity.get('error'):
        click.echo('Capacity · ' + capacity['error'])
    else:
        rows = capacity['requests']
        click.echo(click.style(f'Capacity · {len(rows)} ongoing requests', bold=True))
        groups = defaultdict(Counter)
        for row in rows:
            groups[(row.get('region') or '?', row.get('accelerator') or '?')][capacity_state(row, capacity.get('read_at', now))] += 1
        table(('REGION', 'TYPE', 'REQUESTS', 'STATUS'),
              [(region, accelerator, str(sum(counts.values())),
                ' · '.join(f'{n} {state}' for state, n in sorted(counts.items())))
               for (region, accelerator), counts in sorted(groups.items())],
              flexible=(3,), minimums=(12, 8, 8, 24))
        blockers = Counter(row['reason'] for row in rows if row.get('reason'))
        for reason, count in blockers.items():
            click.echo(f'  {count} requests: {reason}')
        click.echo('Granted capacity does not establish workload activity.')
    dispatcher = snapshot.get('dispatcher') or {}
    if dispatcher.get('mode') in ('dry-run', 'observe-only'):
        click.echo(f"Dispatcher · {dispatcher['mode']} · {dispatcher.get('freshness', 'unknown')}")
    hidden = len(snapshot['experiments']) - len(experiments)
    click.echo(f'\n{hidden} historical/inactive experiments hidden. '
               'Details: jobman board capacity · History: jobman board --all')
    click.echo('Native jobs: jobman status JOB_ID or jobman status --all')
