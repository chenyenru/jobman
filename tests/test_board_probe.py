"""TPU verification tests never run live gcloud, SSH, or device probes."""
import json
import os
from pathlib import Path
import subprocess
import time

import pytest

from jobman.board import BoardRegistry, build_snapshot
from jobman import board_probe
from tests.test_board import make_database


def setup_probe(tmp_path):
    database = make_database(tmp_path / 'state')
    resource = build_snapshot(database, BoardRegistry())['resources'][0]
    key = tmp_path / 'existing-key'
    key.write_text('mock-existing-key')
    key.with_name(key.name + '.pub').write_text('mock-existing-public-key')
    (tmp_path / 'known-hosts').write_text(''.join(
        f'tpu.12345-{index}-Ab+c12 ssh-ed25519 existing-key-{index}\n' for index in range(8)))
    return database, resource, key


class CloudAndWorkers:
    def __init__(self, resource, *, fail_worker=None, change_identity=False, worker_override=None):
        self.resource = resource
        self.fail_worker = fail_worker
        self.change_identity = change_identity
        self.worker_override = worker_override or {}
        self.calls = []
        self.describe_calls = 0

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        prefix = command[:5]
        assert prefix in (['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe'],
                          ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh'])
        assert kwargs['timeout'] in (20, 45)
        assert kwargs['capture_output'] and not kwargs['check']
        if prefix[-1] == 'describe':
            self.describe_calls += 1
            node = {'id': '12345', 'name': self.resource['tpu_name'], 'state': 'READY', 'acceleratorType': 'v6e-32',
                    'networkEndpoints': [{'ipAddress': f'10.1.0.{index + 1}'} for index in range(8)],
                    'createTime': 'replacement' if self.change_identity and self.describe_calls == 2 else 'original'}
            return subprocess.CompletedProcess(command, 0, json.dumps(node), '')
        assert '--plain' in command
        assert '--ssh-flag=-oBatchMode=yes' in command
        assert '--ssh-flag=-oStrictHostKeyChecking=yes' in command
        index = int(next(arg.split('=', 1)[1] for arg in command if arg.startswith('--worker=')))
        assert 'HostKeyAlias=' + f'tpu.12345-{index}-Ab+c12' in command
        assert 'UpdateHostKeys=no' in command
        assert 'IdentitiesOnly=yes' in command
        assert any(arg.startswith('UserKnownHostsFile=') for arg in command)
        if self.fail_worker == index:
            raise subprocess.TimeoutExpired(command, 45)
        worker = {'index': index, 'observed_at': time.time(), 'boot_id': f'boot-{index}',
                  'processes': [], 'device_pids': [], 'device_idle': True, **self.worker_override}
        return subprocess.CompletedProcess(command, 0, json.dumps(worker), '')


def test_verify_unassigned_tpu_checks_every_worker_and_records_positive_idle(tmp_path):
    database, resource, key = setup_probe(tmp_path)
    runner = CloudAndWorkers(resource)
    result = board_probe.probe_resource(database, resource, runner=runner, key_path=key, known_hosts_path=key.parent / 'known-hosts')
    assert result['error'] is None
    assert result['workers_expected'] == result['workers_observed'] == 8
    assert len(runner.calls) == 10
    current = build_snapshot(database, BoardRegistry())['resources'][0]
    assert current['availability']['state'] == 'IDLE'
    assert current['verified_idle'] is True
    assert current['worker_observation']['workers_observed'] == 8


def test_ssh_failure_never_preserves_previous_idle_proof(tmp_path):
    database, resource, key = setup_probe(tmp_path)
    success = board_probe.probe_resource(database, resource, runner=CloudAndWorkers(resource), key_path=key, known_hosts_path=key.parent / 'known-hosts')
    assert success['error'] is None
    failed = board_probe.probe_resource(database, resource, runner=CloudAndWorkers(resource, fail_worker=2), key_path=key, known_hosts_path=key.parent / 'known-hosts')
    assert failed['error']
    current = build_snapshot(database, BoardRegistry())['resources'][0]
    assert current['worker_observation']['state'] == 'UNKNOWN'
    assert current['verified_idle'] is False


@pytest.mark.parametrize('override', [{'index': 99}, {'observed_at': 1.0}, {'device_pids': None},
                                     {'device_idle': False}, {'boot_id': ''}, {'error': 'permission denied'}])
def test_uncertain_worker_response_is_not_available(tmp_path, override):
    database, resource, key = setup_probe(tmp_path)
    board_probe.probe_resource(database, resource, runner=CloudAndWorkers(resource, worker_override=override), key_path=key, known_hosts_path=key.parent / 'known-hosts')
    current = build_snapshot(database, BoardRegistry())['resources'][0]
    assert current['availability']['can_assign'] is False
    assert current['worker_observation']['state'] == 'UNKNOWN'


def test_replacement_during_ssh_wave_rejects_all_old_worker_proof(tmp_path):
    database, resource, key = setup_probe(tmp_path)
    result = board_probe.probe_resource(database, resource, runner=CloudAndWorkers(resource, change_identity=True), key_path=key, known_hosts_path=key.parent / 'known-hosts')
    assert 'changed during' in result['error']
    current = build_snapshot(database, BoardRegistry())['resources'][0]
    assert current['verified_idle'] is False
    assert current['worker_observation']['state'] == 'UNKNOWN'


def test_missing_ssh_credentials_never_creates_or_publishes_keys(tmp_path):
    database, resource, key = setup_probe(tmp_path)
    runner = CloudAndWorkers(resource)
    key.unlink()
    result = board_probe.probe_resource(database, resource, runner=runner, key_path=key, known_hosts_path=key.parent / 'known-hosts')
    assert 'existing SSH' in result['error']
    assert len(runner.calls) == 1
    assert not key.exists()


def test_selection_identity_change_avoids_cloud_and_ssh(tmp_path):
    database, resource, key = setup_probe(tmp_path)
    resource['assignment_identity'] = dict(resource['assignment_identity'], generation=999)
    result = board_probe.probe_resource(database, resource,
        runner=lambda *args, **kwargs: pytest.fail('No probe should run for a stale selection'), key_path=key, known_hosts_path=key.parent / 'known-hosts')
    assert 'Resource identity changed' in result['error']


@pytest.mark.parametrize('accelerator,count,expected', [('v6e-32', 8, ('vfio', 4)),
    ('v6e-8', 1, ('vfio', 8)), ('v5p-128', 16, ('vfio', 4)),
    ('v5p-8', 1, ('accel', 4)), ('v4-32', 4, ('accel', 4))])
def test_known_topology_requires_exact_local_device_count(accelerator, count, expected):
    assert board_probe._topology(accelerator, count) == expected


@pytest.mark.parametrize('accelerator,count', [('v7-8', 1), ('v6e-32', 0), ('v6e-256', 64), ('v6e-32', 3)])
def test_unsupported_topology_fails_closed(accelerator, count):
    with pytest.raises(ValueError):
        board_probe._topology(accelerator, count)


def test_device_permission_error_does_not_mean_no_holders(tmp_path, monkeypatch):
    devices = tmp_path / 'devices'
    devices.mkdir()
    (devices / '0').write_text('mock-device')
    monkeypatch.setattr(board_probe, 'Path', lambda _: devices)
    monkeypatch.setattr(board_probe.subprocess, 'run', lambda command, **kwargs:
                        subprocess.CompletedProcess(command, 1, '', 'Permission denied'))
    assert board_probe.device_pids('vfio', 1) is None


def test_missing_expected_device_does_not_mean_idle(tmp_path, monkeypatch):
    monkeypatch.setattr(board_probe, 'Path', lambda _: tmp_path)
    monkeypatch.setattr(board_probe.subprocess, 'run', lambda *args, **kwargs: pytest.fail('Device count mismatch'))
    assert board_probe.device_pids('vfio', 4) is None


def test_read_only_script_ignores_literal_sleep_but_not_unknown_shell(tmp_path, monkeypatch):
    proc = tmp_path / 'proc'
    proc.mkdir()
    def add_process(pid, args):
        folder = proc / str(pid)
        folder.mkdir()
        fields = ['S', '1'] + ['0'] * 17 + ['123']
        (folder / 'stat').write_text(f'{pid} (mock) ' + ' '.join(fields))
        (folder / 'cmdline').write_bytes(('\0'.join(args) + '\0').encode())
        (folder / 'exe').symlink_to('/usr/bin/bash' if args[0] == 'bash' else '/usr/bin/python3')
    add_process(os.getpid(), ['python3', '-c', 'self'])
    add_process(999991, ['bash', '-c', 'while true; do sleep 3600; done'])
    boot = proc / 'sys/kernel/random'
    boot.mkdir(parents=True)
    (boot / 'boot_id').write_text('boot')
    real_path = Path
    monkeypatch.setattr(board_probe, 'Path', lambda value: proc / str(value)[6:]
                        if str(value).startswith('/proc/') else proc if str(value) == '/proc' else real_path(value))
    monkeypatch.setattr(board_probe, 'device_pids', lambda *args: [])
    result = board_probe._worker_probe({'index': 0, 'family': 'vfio', 'devices_expected': 8})
    assert result['device_idle'] is True
    add_process(999992, ['bash', '/some/unknown-workload.sh'])
    result = board_probe._worker_probe({'index': 0, 'family': 'vfio', 'devices_expected': 8})
    assert result['device_idle'] is False
    assert 'Unclassified shell' in result['error']


def test_unclassified_process_reports_executable_path_without_arguments(tmp_path, monkeypatch):
    proc = tmp_path / 'proc'
    proc.mkdir()
    def add_process(pid, args, executable):
        folder = proc / str(pid)
        folder.mkdir()
        fields = ['S', '1'] + ['0'] * 17 + ['123']
        (folder / 'stat').write_text(f'{pid} (mock) ' + ' '.join(fields))
        (folder / 'cmdline').write_bytes(('\0'.join(args) + '\0').encode())
        (folder / 'exe').symlink_to(executable)
    add_process(os.getpid(), ['python3', '-c', 'self'], '/usr/bin/python3')
    add_process(999991, ['/opt/vendor/agent', '--token=must-not-leak'], '/opt/vendor/agent')
    boot = proc / 'sys/kernel/random'
    boot.mkdir(parents=True)
    (boot / 'boot_id').write_text('boot')
    real_path = Path
    monkeypatch.setattr(board_probe, 'Path', lambda value: proc / str(value)[6:]
                        if str(value).startswith('/proc/') else proc if str(value) == '/proc' else real_path(value))
    monkeypatch.setattr(board_probe, 'device_pids', lambda *args: [])
    result = board_probe._worker_probe({'index': 0, 'family': 'vfio', 'devices_expected': 8})
    assert result['processes'] == [{'pid': 999991, 'executable': '/opt/vendor/agent'}]
    assert 'token' not in json.dumps(result)


def test_v5p_holder_profile_requires_exact_executable_and_service(tmp_path, monkeypatch):
    proc = tmp_path / 'proc'
    proc.mkdir()
    def add_process(pid, executable, unit):
        folder = proc / str(pid)
        folder.mkdir()
        fields = ['S', '1'] + ['0'] * 17 + ['123']
        (folder / 'stat').write_text(f'{pid} (mock) ' + ' '.join(fields))
        (folder / 'cmdline').write_bytes((executable + '\0').encode())
        (folder / 'exe').symlink_to(executable)
        (folder / 'cgroup').write_text(f'0::/system.slice/{unit}\n')
    add_process(os.getpid(), '/usr/bin/python3', 'test.service')
    add_process(999991, '/usr/bin/python3.10 (deleted)', 'networkd-dispatcher.service')
    boot = proc / 'sys/kernel/random'
    boot.mkdir(parents=True)
    (boot / 'boot_id').write_text('boot')
    real_path = Path
    monkeypatch.setattr(board_probe, 'Path', lambda value: proc / str(value)[6:]
                        if str(value).startswith('/proc/') else proc if str(value) == '/proc' else real_path(value))
    monkeypatch.setattr(board_probe, 'device_pids', lambda *args: [])
    request = {'index': 0, 'family': 'vfio', 'devices_expected': 4,
               'platform_profile': 'v5p-multihost-holder'}
    assert board_probe._worker_probe(request)['device_idle'] is True
    (proc / '999991/cgroup').write_text('0::/user.slice/user-workload.service\n')
    result = board_probe._worker_probe(request)
    assert result['device_idle'] is False
    assert result['processes'][0]['systemd_units'] == ['user-workload.service']


def test_worker_authentication_error_keeps_valid_cloud_timestamp(tmp_path):
    database, resource, key = setup_probe(tmp_path)
    board_probe.probe_resource(database, resource, runner=CloudAndWorkers(resource), key_path=key, known_hosts_path=key.parent / 'known-hosts')
    key.unlink()
    result = board_probe.probe_resource(database, resource, runner=CloudAndWorkers(resource), key_path=key, known_hosts_path=key.parent / 'known-hosts')
    assert result['error']
    current = build_snapshot(database, BoardRegistry())['resources'][0]
    assert current['cloud_state'] == 'READY'
    assert current['cloud_error'] is None
    assert current['worker_observation']['state'] == 'UNKNOWN'
    assert current['verified_idle'] is False


def test_malformed_cloud_response_is_a_bounded_diagnostic_error(tmp_path):
    database, resource, key = setup_probe(tmp_path)
    result = board_probe.probe_resource(database, resource, key_path=key, known_hosts_path=key.parent / 'known-hosts',
        runner=lambda command, **kwargs: subprocess.CompletedProcess(command, 0, '[]', ''))
    assert 'not an object' in result['error']
    assert build_snapshot(database, BoardRegistry())['resources'][0]['verified_idle'] is False


def test_fake_or_duplicate_device_nodes_cannot_prove_idle(tmp_path, monkeypatch):
    devices = tmp_path / 'devices'
    devices.mkdir()
    (devices / '0').write_text('ordinary file, not a TPU device')
    real_path = Path
    monkeypatch.setattr(board_probe, 'Path', lambda value: devices if value == '/dev/vfio' else real_path(value))
    monkeypatch.setattr(board_probe.subprocess, 'run', lambda *args, **kwargs: pytest.fail('Non-device must never reach fuser'))
    assert board_probe.device_pids('vfio', 1) is None


def test_configured_relative_ssh_key_and_existing_aliases_are_used_without_edits(tmp_path, monkeypatch):
    database, resource, key = setup_probe(tmp_path)
    queue = dict(database.queue('q'))
    config = json.loads(queue['config_json'])
    # A space in the path must survive gcloud's flag parsing as a literal SSH
    # remainder argument, rather than being split into extra options.
    configured = tmp_path / 'config keys' / 'worker identity'
    configured.parent.mkdir()
    configured.write_text('existing-private-key')
    configured.with_name(configured.name + '.pub').write_text('existing-public-key')
    config['remote']['ssh_key'] = 'config keys/worker identity'
    queue.update(config_json=json.dumps(config), config_path=str(tmp_path / 'queue.yaml'))
    monkeypatch.setattr(database, 'queue', lambda _: queue)
    hosts = tmp_path / 'known-hosts'
    before = hosts.read_bytes()
    runner = CloudAndWorkers(resource)
    result = board_probe.probe_resource(database, resource, runner=runner, known_hosts_path=hosts)
    assert result['error'] is None
    for command in runner.calls:
        if command[4] == 'ssh':
            assert '--ssh-key-file=' + str(configured) in command
            assert command[command.index('-i') + 1] == str(configured)
            assert any(arg == 'UserKnownHostsFile="' + str(hosts) + '"' for arg in command)
    assert hosts.read_bytes() == before
    assert configured.read_text() == 'existing-private-key'


@pytest.mark.parametrize('case', ['missing', 'ambiguous', 'wrong-node', 'wrong-worker', 'revoked', 'hashed'])
def test_uncertain_existing_ssh_trust_blocks_before_ssh_without_repair(tmp_path, case):
    database, resource, key = setup_probe(tmp_path)
    hosts = tmp_path / 'known-hosts'
    original = hosts.read_text()
    if case == 'missing': hosts.unlink()
    if case == 'ambiguous': hosts.write_text(original + 'tpu.12345-0-XyZ789 ssh-ed25519 second-existing-key\n')
    if case == 'wrong-node': hosts.write_text(original.replace('12345', '123456'))
    if case == 'wrong-worker': hosts.write_text(original.replace('tpu.12345-0-', 'tpu.12345-10-'))
    if case == 'revoked': hosts.write_text(original + '@revoked tpu.12345-0-Ab+c12 ssh-ed25519 revoked-key\n')
    if case == 'hashed': hosts.write_text('|1|opaque|hash ssh-ed25519 existing-key\n')
    before = hosts.read_bytes() if hosts.exists() else None
    runner = CloudAndWorkers(resource)
    result = board_probe.probe_resource(database, resource, runner=runner, key_path=key, known_hosts_path=hosts)
    assert result['error']
    assert len(runner.calls) == 1
    assert (hosts.read_bytes() if hosts.exists() else None) == before
    assert build_snapshot(database, BoardRegistry())['resources'][0]['verified_idle'] is False


def test_host_aliases_bind_numeric_cloud_id_and_exact_worker_index(tmp_path):
    hosts = tmp_path / 'known-hosts'
    hosts.write_text('tpu.456-0 ssh-ed25519 key0\n'
                     'tpu.456-1-Z+1/a= ssh-ed25519 key1\n'
                     'tpu.456-10 ssh-ed25519 unrelated-worker\n'
                     'tpu.4567-0 ssh-ed25519 unrelated-node\n')
    assert board_probe._known_host_aliases({'id': 456}, 2, hosts) == ['tpu.456-0', 'tpu.456-1-Z+1/a=']
    with pytest.raises(ValueError, match='numeric ID'):
        board_probe._known_host_aliases({'id': True}, 2, hosts)
