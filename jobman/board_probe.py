"""Explicit, bounded read-only verification of one TPU's actual workers.

This is diagnostic evidence, never launch/takeover authority. No cloud resource,
SSH authorization, workload, process, or storage object is modified.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import inspect
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

from jobman.board_observations import begin_worker_observation, publish_worker_observations

CLOUD_TIMEOUT_SECONDS = 20
WORKER_TIMEOUT_SECONDS = 45
MAX_VERIFY_WORKERS = 16
MAX_OUTPUT_BYTES = 131072


def device_pids(family, expected):
    """Read exact device ownership; never hide an unclassified fuser failure.

    Root fuser can fail to stat unrelated descriptors on user-owned GCSFuse.
    Only stable kernel-proven nodev GCSFuse descriptors on another filesystem
    are excluded, using snapshots surrounding a fresh second fuser invocation.
    Neither the denied paths nor bucket mounts are dereferenced or listed.
    Everything is nested so getsource(device_pids) remains remotely deployable.
    """
    import json
    import stat

    kernel_source = r'''
import json,os,re,stat,sys
from pathlib import Path
q=json.loads(sys.argv[1])
targets=[]
for name in q['paths']:
    assert re.fullmatch(r'/dev/(?:vfio/[0-9]+|accel[0-9]+)',name)
    value=os.stat(name)
    assert stat.S_ISCHR(value.st_mode)
    targets.append(dict(path=name,dev=f'{os.major(value.st_dev)}:{os.minor(value.st_dev)}',
                        ino=value.st_ino,rdev=value.st_rdev))
fds=[]
for pid,fd in q['warnings']:
    assert type(pid) is int and pid>1 and type(fd) is int and fd>=0
    proc=Path('/proc')/str(pid)
    def ticks():return (proc/'stat').read_text().rsplit(')',1)[1].split()[19]
    def fdinfo():
        fields={key.strip():value.strip() for key,value in
                (line.split(':',1) for line in (proc/'fdinfo'/str(fd)).read_text().splitlines())}
        assert fields['mnt_id'].isdigit() and fields['ino'].isdigit()
        return int(fields['mnt_id']),int(fields['ino'])
    before=ticks();namespace=os.readlink(proc/'ns/mnt');mount_id,inode=fdinfo()
    rows=[line.split() for line in (proc/'mountinfo').read_text().splitlines()
          if line.split()[0]==str(mount_id)]
    assert len(rows)==1
    mount=rows[0];separator=mount.index('-')
    assert re.fullmatch(r'[0-9]+:[0-9]+',mount[2])
    value=dict(pid=pid,fd=fd,start_ticks=before,namespace=namespace,mount_id=mount_id,
               ino=inode,dev=mount[2],mount_options=sorted(mount[5].split(',')),
               filesystem=mount[separator+1])
    assert ticks()==before and os.readlink(proc/'ns/mnt')==namespace and fdinfo()==(mount_id,inode)
    fds.append(value)
print(json.dumps(dict(targets=targets,fds=fds),sort_keys=True))
'''

    def owners(result):
        if result.returncode == 0 and re.fullmatch(r'(?:\s*\d+)+\s*', result.stdout):
            return sorted(set(map(int, result.stdout.split())))
        return None

    def warnings(result):
        if result.returncode != 1 or result.stdout.strip() or not result.stderr.strip():
            return None
        found = []
        for line in result.stderr.splitlines():
            match = re.fullmatch(r'Cannot stat file /proc/([0-9]+)/fd/([0-9]+): Permission denied', line)
            if not match:
                return None
            found.append(tuple(map(int, match.groups())))
        return sorted(set(found)) if 0 < len(found) <= 32 else None

    def snapshot(paths, denied):
        result = subprocess.run(['sudo', '-n', 'python3', '-c', kernel_source,
                                 json.dumps(dict(paths=paths, warnings=denied))],
                                capture_output=True, text=True, timeout=15)
        if result.returncode or result.stderr.strip() or len(result.stdout) > 65536:
            return None
        value = json.loads(result.stdout)
        targets, fds = value['targets'], value['fds']
        if [item['path'] for item in targets] != paths or len(fds) != len(denied):
            return None
        target_devices = {item['dev'] for item in targets}
        target_objects = {(item['dev'], item['ino']) for item in targets}
        if [(item['pid'], item['fd']) for item in fds] != denied:
            return None
        for item in fds:
            # A different nodev GCSFuse filesystem cannot supply any of these
            # host VFIO/accel device nodes. Merely differing path strings or
            # dismissing all Permission denied output would not establish this.
            if (item['filesystem'] != 'fuse.gcsfuse' or 'nodev' not in item['mount_options']
                    or item['dev'] in target_devices or (item['dev'], item['ino']) in target_objects
                    or type(item['ino']) is not int or item['ino'] <= 0
                    or not str(item['start_ticks']).isdigit()):
                return None
        return value

    directory = Path('/dev/vfio') if family == 'vfio' else Path('/dev')
    try:
        paths = sorted(str(p) for p in directory.iterdir()
                 if (p.name.isdecimal() if family == 'vfio' else re.fullmatch(r'accel[0-9]+', p.name)))
        if len(paths) != expected:
            return None
        devices = [Path(path).stat() for path in paths]
        if (any(not stat.S_ISCHR(device.st_mode) for device in devices)
                or len({device.st_rdev for device in devices}) != expected):
            return None
        result = subprocess.run(['sudo', '-n', 'fuser', *paths], capture_output=True, text=True, timeout=10)
        if result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip():
            return []
        occupied = owners(result)
        if occupied is not None:
            return occupied
        denied = warnings(result)
        if denied is None:
            return None
        before = snapshot(paths, denied)
        if before is None:
            return None
        repeated = subprocess.run(['sudo', '-n', 'fuser', *paths], capture_output=True, text=True, timeout=10)
        occupied = owners(repeated)
        if occupied is not None:
            return occupied
        if warnings(repeated) != denied:
            return None
        after = snapshot(paths, denied)
        if after is not None and before == after:
            return []
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError):
        pass
    return None



def _worker_probe(request):
    """Only kernel-local process/device metadata is examined on the TPU."""
    import hashlib
    import os
    import stat

    own = set()
    parent = os.getpid()
    while parent > 1 and parent not in own:
        own.add(parent)
        parent = int((Path('/proc') / str(parent) / 'stat').read_text().rsplit(')', 1)[1].split()[1])
    processes = []
    uncertain = False
    safe_sleep = re.compile(r'(?:exec\s+)?sleep\s+(?:[0-9]+(?:[smhd])?|infinity)\s*;?')
    safe_loop = re.compile(r'while\s+(?:true|:)\s*;\s*do\s+sleep\s+[0-9]+(?:[smhd])?\s*;\s*done\s*;?')
    allowed_hashes = set(request.get('capacity_script_sha256', []))
    allowed_hashes = {value for value in allowed_hashes
                      if isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value)}
    # Exact distribution paths prevent argv names from disguising an unrelated
    # executable. Unknown binaries are unverified, including CPU-only prep work.
    plumbing = {
        '/usr/lib/systemd/systemd', '/usr/lib/systemd/systemd-journald',
        '/usr/lib/systemd/systemd-udevd', '/usr/lib/systemd/systemd-networkd',
        '/usr/lib/systemd/systemd-resolved', '/usr/lib/systemd/systemd-timesyncd',
        '/usr/lib/systemd/systemd-logind', '/usr/libexec/polkitd',
        '/usr/lib/polkit-1/polkitd', '/usr/libexec/accounts-daemon',
        '/usr/lib/udisks2/udisksd', '/usr/sbin/sshd', '/usr/sbin/cron',
        '/usr/sbin/rsyslogd', '/usr/sbin/irqbalance', '/usr/sbin/agetty',
        '/usr/bin/dbus-daemon', '/usr/bin/login', '/usr/bin/gcsfuse',
        '/usr/bin/google_guest_agent', '/usr/bin/google_osconfig_agent',
        '/usr/bin/google_guest_agent_manager', '/usr/bin/google_cloud_ops_agent_wrapper',
        '/usr/bin/google_cloud_ops_agent_engine',
    }
    shells = {'/usr/bin/bash', '/usr/bin/dash', '/usr/bin/zsh', '/bin/bash', '/bin/dash', '/bin/sh'}

    def process_units(entry):
        try:
            return sorted({
                component
                for line in (entry / 'cgroup').read_text().splitlines()
                for component in line.split(':', 2)[-1].split('/')
                if (component.endswith('.service') and len(component) <= 256
                    and re.fullmatch(r'[ -~]+', component))
            })[:8]
        except OSError:
            return None

    def process_ancestors(entry):
        ancestors = []
        seen = {int(entry.name)}
        current = entry
        try:
            for _ in range(6):
                parent_pid = int((current / 'stat').read_text().rsplit(')', 1)[1].split()[1])
                if parent_pid <= 1 or parent_pid in seen:
                    break
                seen.add(parent_pid)
                current = Path('/proc') / str(parent_pid)
                executable = os.readlink(current / 'exe')
                if executable.startswith('/lib/'):
                    executable = '/usr' + executable
                ancestor = {'executable': executable}
                units = process_units(current)
                if units:
                    ancestor['systemd_units'] = units
                ancestors.append(ancestor)
            return ancestors
        except (OSError, ValueError, IndexError):
            return ancestors

    def v5p_holder_plumbing(executable, units, ancestors):
        if request.get('platform_profile') != 'v5p-multihost-holder' or units is None:
            return False
        container_agents = {
            '/agents/bin/service_agent', '/fake_tensorflow/main',
            '/monitoring_agent/bin/monitoringAgent', '/opt/collectd/sbin/collectd',
            '/runtime_monitor_files/bin/runtime_monitor', '/tpu_agents/bin/healthAgent',
            '/vbar_control_agent_files/bin/vbar_control_agent',
        }
        exact_services = {
            '/usr/bin/containerd': {'containerd.service'},
            '/usr/bin/containerd-shim-runc-v2': {'containerd.service'},
            '/usr/bin/dockerd': {'docker.service'},
            '/usr/bin/udevadm': {'systemd-udevd.service'},
            '/usr/libexec/packagekitd': {'packagekit.service'},
            '/usr/sbin/chronyd': {'chrony.service'},
            '/usr/sbin/multipathd': {'multipathd.service'},
        }
        if executable in container_agents:
            return units == []
        if executable in exact_services:
            return units == sorted(exact_services[executable])
        if executable.startswith('/snap/snapd/') and executable.endswith('/usr/lib/snapd/snapd'):
            return units == ['snapd.service']
        if executable == '/usr/lib/snapd/snapd':
            return units == ['snapd.service']
        if executable in {'/usr/bin/python3.10', '/usr/bin/python3.10 (deleted)'}:
            return units in [['networkd-dispatcher.service'], ['unattended-upgrades.service']]
        if executable == '/usr/bin/docker':
            if units in [[service] for service in (
                'cloud-ssa-agents.service', 'google-collectd.service',
                'google-runtime-monitor.service', 'healthagent.service',
                'monitoringagent.service', 'tpu-runtime.service',
                'vbarcontrolagent.service')]:
                return True
            return units == [] and ancestors[:2] == [
                {'executable': '/runtime_monitor_files/bin/runtime_monitor'},
                {'executable': '/usr/bin/containerd-shim-runc-v2',
                 'systemd_units': ['containerd.service']},
            ]
        if executable == '/usr/sbin/agetty (deleted)':
            return units in [['getty@tty1.service'], ['serial-getty@ttyS0.service']]
        if executable == '/usr/lib/systemd/systemd (deleted)':
            return units == [] or (len(units) == 1 and re.fullmatch(r'user@[0-9]+\.service', units[0]))
        return False

    def v5p_holder_shell(executable, units, ancestors):
        if request.get('platform_profile') != 'v5p-multihost-holder' or units is None:
            return False
        shim = {'executable': '/usr/bin/containerd-shim-runc-v2',
                'systemd_units': ['containerd.service']}
        return ((executable == '/usr/bin/dash' and units == ['cloud-ssa-agents.service'])
                or (executable == '/bin/dash' and units == [] and ancestors[:1] == [shim])
                or (executable == '/bin/bash' and units == [] and ancestors[:2] == [
                    {'executable': '/bin/dash'}, shim]))

    def holder_script(entry, args):
        # Bash retains its actual executing script on fd 255. Read that inode,
        # never a discovered pathname or mounted bucket, and bind it to the
        # harmless current capacity script approved by the controller.
        if not allowed_hashes or len(args) != 2:
            return None
        expected = args[1]
        if not re.fullmatch(r'/home/[A-Za-z0-9_-]+/\.local/state/jobman/jobs/[A-Za-z0-9._-]+/attempt-[0-9]+/run\.sh', expected):
            return None
        descriptor = entry / 'fd/255'
        try:
            if os.readlink(descriptor) != expected:
                return None
            details = (entry / 'fdinfo/255').read_text()
            match = re.search(r'^mnt_id:\s*([0-9]+)$', details, re.M)
            if not match:
                return None
            mounts = [line.split() for line in (entry / 'mountinfo').read_text().splitlines()
                      if line.split()[0] == match.group(1)]
            if len(mounts) != 1:
                return None
            mount = mounts[0]
            if mount[mount.index('-') + 1] not in {'ext4', 'xfs', 'btrfs', 'overlay', 'tmpfs'}:
                return None
            with descriptor.open('rb') as handle:
                metadata = os.fstat(handle.fileno())
                if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > 65536:
                    return None
                code = handle.read(65537)
            if (len(code) > 65536 or hashlib.sha256(code).hexdigest() not in allowed_hashes
                    or os.readlink(descriptor) != expected
                    or (entry / 'fdinfo/255').read_text() != details):
                return None
            return expected
        except (OSError, ValueError, IndexError):
            return None

    entries = {}
    unknown_shells = {}
    verified_holders = {}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal() or int(entry.name) in own:
            continue
        try:
            before = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
            if before[0] == 'Z':
                continue
            args = [arg for arg in (entry / 'cmdline').read_bytes().decode(errors='replace').split('\0') if arg]
            if not args:
                # Empty cmdline is normal only for a kernel thread. Userspace
                # processes can hide argv, so the executable must also be absent.
                try:
                    os.readlink(entry / 'exe')
                except FileNotFoundError:
                    continue
                uncertain = True
                continue
            executable = os.readlink(entry / 'exe')
            if executable.startswith('/lib/'):
                executable = '/usr' + executable
            units = process_units(entry)
            ancestors = (process_ancestors(entry)
                         if (executable == '/usr/bin/docker' and units == []) or executable in shells else [])
            pid = int(entry.name)
            entries[pid] = int(before[1])
            if executable in shells:
                if v5p_holder_shell(executable, units, ancestors):
                    pass
                elif len(args) == 1 or (len(args) == 2 and args[1] == '-l'):
                    # A shell consuming a script on stdin can have no argv.
                    # Only a sleeping terminal shell is ordinary idle plumbing.
                    if before[0] != 'S' or int(before[4]) == 0:
                        unknown_shells[pid] = (args, executable, units)
                elif len(args) == 3 and args[1] == '-c' and (
                        safe_sleep.fullmatch(args[-1]) or safe_loop.fullmatch(args[-1])):
                    pass
                else:
                    script = holder_script(entry, args)
                    if script:
                        verified_holders[pid] = script
                    else:
                        unknown_shells[pid] = (args, executable, units)
            elif executable in {'/usr/bin/sleep', '/bin/sleep'} and len(args) == 2 and re.fullmatch(r'(?:[0-9]+(?:[smhd])?|infinity)', args[1]):
                pass
            elif executable in plumbing:
                pass
            elif v5p_holder_plumbing(executable, units, ancestors):
                pass
            else:
                # Process presence is useful evidence even before a training
                # binary opens devices; its purpose is deliberately unclassified.
                # Record only the kernel-resolved executable path. Arguments can
                # contain credentials and are neither needed nor safe diagnostic
                # evidence for constructing a narrow workload adapter.
                process = {'pid': pid, 'executable': executable}
                if units:
                    process['systemd_units'] = units
                ancestors = ancestors or process_ancestors(entry)
                if ancestors:
                    process['ancestors'] = ancestors
                processes.append(process)
                uncertain = True
            after = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
            if before[19] != after[19] or after[0] == 'Z':
                uncertain = True
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (PermissionError, OSError, ValueError, IndexError):
            uncertain = True
    def holder_wrapper(body, script):
        # Match only the preinstalled-source wrapper emitted by Jobman. Exports
        # must be inert shell literals, never substitutions, functions, or traps.
        root = script.rsplit('/', 1)[0]
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        prefix = ['set -euo pipefail', 'mkdir -p ' + root,
                  'mkdir -p ' + root + '/source', 'cd ' + root + '/source']
        if len(lines) < 6 or lines[:4] != prefix or lines[-1] != 'bash ' + script:
            return False
        literal_export = re.compile(r"export ([A-Za-z_][A-Za-z0-9_]*)=(?:[A-Za-z0-9_@%+=:,./-]+|'[^']*')")
        for line in lines[4:-1]:
            matched = literal_export.fullmatch(line)
            if not matched or matched.group(1) in {'BASH_ENV', 'ENV', 'LD_PRELOAD', 'LD_AUDIT'}:
                return False
        return True

    # Jobman's final shell command waits for its exact known holder child. Do
    # not ignore arbitrary scripts just because some descendant happens to sleep.
    holder_path = re.compile(r'/home/[A-Za-z0-9_-]+/\.local/state/jobman/jobs/[A-Za-z0-9._-]+/attempt-[0-9]+/run\.sh')
    for pid, (args, executable, units) in unknown_shells.items():
        children = [child for child, parent in entries.items() if parent == pid]
        body = args[-1] if len(args) == 3 and args[1] in {'-c', '-lc'} else None
        child = children[0] if len(children) == 1 else None
        path = verified_holders.get(child)
        if (body is None or path is None
                or not holder_wrapper(body, path)):
            uncertain = True
            process = {'pid': pid, 'executable': executable}
            if units:
                process['systemd_units'] = units
            if len(args) == 2 and holder_path.fullmatch(args[1]):
                process['script_path'] = args[1]
            ancestors = process_ancestors(Path('/proc') / str(pid))
            if ancestors:
                process['ancestors'] = ancestors
            processes.append(process)
    pids = device_pids(request['family'], request['devices_expected'])
    result = {'index': request['index'], 'observed_at': time.time(),
              'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
              'processes': processes, 'device_pids': pids,
              'device_idle': pids == [] and not processes and not uncertain}
    if pids is None or uncertain:
        result['error_code'] = 'DEVICE_UNVERIFIED' if pids is None else 'PROCESS_UNCLASSIFIED'
        result['error'] = ('Device ownership could not be verified.' if pids is None else
                           'Unclassified shell, executable, or inaccessible process ownership requires a workload adapter.')
    return result


def _worker_source() -> str:
    return ('import json,re,subprocess,sys,time\nfrom pathlib import Path\n'
            + inspect.getsource(device_pids) + '\n' + inspect.getsource(_worker_probe)
            + '\nprint(json.dumps(_worker_probe(json.loads(sys.argv[1])),sort_keys=True))\n')


def _topology(accelerator: str, count: int) -> tuple[str, int]:
    match = re.fullmatch(r'(v2|v3|v4|v5p|v5e|v6e)-([0-9]+)', accelerator)
    if not match or not 0 < count <= MAX_VERIFY_WORKERS:
        raise ValueError('Read-only verification supports known TPU families with at most 16 workers.')
    family, size = match.group(1), int(match.group(2))
    divisor = count * (1 if family in {'v5e', 'v6e'} else 2)
    if size % divisor or not 1 <= size // divisor <= 8:
        raise ValueError('Exact accelerator device count per worker could not be established.')
    # Multi-host v5p TPU VMs expose their local TPU devices through VFIO (the
    # same interface used by the validated v5p-128 training launchers). Small
    # single-host v5p slices retain the accel character-device interface.
    device_family = 'vfio' if family in {'v5e', 'v6e'} or (family == 'v5p' and count > 1) else 'accel'
    return device_family, size // divisor


def _run(runner, command, *, timeout):
    result = runner(command, text=True, capture_output=True, check=False, timeout=timeout)
    if result.returncode:
        raise ValueError('Read-only command failed: ' + (result.stderr or 'no diagnostic output')[-800:])
    if len(result.stdout or '') > MAX_OUTPUT_BYTES:
        raise ValueError('Read-only command returned too much output.')
    return result


def _describe(runner, identity):
    result = _run(runner, ['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', identity['tpu_name'],
                          '--project=' + identity['project'], '--zone=' + identity['zone'], '--format=json'],
                  timeout=CLOUD_TIMEOUT_SECONDS)
    node = json.loads(result.stdout)
    if not isinstance(node, dict):
        raise ValueError('Cloud TPU response is not an object.')
    expected_name = identity['tpu_name']
    full_name = str(node.get('name', ''))
    full_pattern = (r'projects/(?:' + re.escape(identity['project']) + r'|[0-9]+)/locations/'
                    + re.escape(identity['zone']) + r'/nodes/' + re.escape(expected_name))
    if (full_name != expected_name and not re.fullmatch(full_pattern, full_name)) or node.get('acceleratorType') != identity['accelerator']:
        raise ValueError('Cloud TPU name, project, zone, or accelerator identity does not match the selected resource.')
    endpoints = node.get('networkEndpoints')
    if not isinstance(endpoints, list) or not endpoints or (not isinstance(node.get('createTime'), str) or not node['createTime']):
        raise ValueError('Cloud response lacks exact worker topology or TPU creation identity.')
    return node


def _known_host_aliases(node: dict, workers: int, known_hosts: Path) -> list[str]:
    """Select existing gcloud trust for this exact immutable TPU ID/worker.

    gcloud uses tpu.<node.id>-<index>, optionally followed by the last six
    characters of the worker's ed25519 host key. A single existing alias is
    enough for strict SSH to authenticate that known key; missing/ambiguous
    trust is a blocker, never permission to install or replace a key.
    """
    node_id = node.get('id')
    if type(node_id) not in (str, int) or not re.fullmatch(r'[1-9][0-9]*', str(node_id)):
        raise ValueError('Cloud TPU response lacks an immutable numeric ID for existing SSH host trust.')
    try:
        with known_hosts.open() as handle:
            contents = handle.read(2_000_001)
        if len(contents) > 2_000_000:
            raise ValueError('Existing gcloud SSH known-hosts file exceeds the read limit.')
    except OSError as exc:
        raise ValueError('Existing gcloud SSH host trust is unavailable; verification will not create or repair it.') from exc
    trusted = set()
    revoked = set()
    for line in contents.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith('#'):
            continue
        marker = fields.pop(0) if fields[0].startswith('@') else None
        if len(fields) < 3 or marker not in (None, '@revoked'):
            continue
        for alias in fields[0].split(','):
            if re.fullmatch(r'tpu\.' + re.escape(str(node_id)) + r'-[0-9]+(?:-[A-Za-z0-9+/=]{6})?', alias):
                (revoked if marker == '@revoked' else trusted).add(alias)
    aliases = []
    for index in range(workers):
        prefix = f'tpu.{node_id}-{index}'
        matches = sorted(alias for alias in trusted if alias == prefix or alias.startswith(prefix + '-'))
        if any(alias == prefix or alias.startswith(prefix + '-') for alias in revoked):
            raise ValueError(f'Existing SSH trust for TPU worker {index} is revoked; manual trust review is required.')
        if len(matches) != 1:
            reason = 'missing' if not matches else 'ambiguous'
            raise ValueError(f'Existing SSH trust for TPU worker {index} is {reason}; verification will not repair it.')
        aliases.append(matches[0])
    return aliases


def probe_resource(database, resource: dict, *, runner=subprocess.run, now=time.time,
                   key_path: Path | None = None, known_hosts_path: Path | None = None) -> dict:
    """Probe one exact TPU identity and publish controller-local evidence.

    All workers are checked concurrently within one bounded wave. Existing SSH
    credentials and host trust are required; this does not install keys, accept
    unknown host keys, or bootstrap TPU permissions.
    """
    rid = resource['resource_id']
    identity = database.resource_observation_identity(rid)
    result = {'resource_id': rid, 'observed_at': now(), 'workers_expected': 0,
              'workers_observed': 0, 'error': None}
    context = None
    workers = []
    cloud_attempted = False
    cloud_verified = False
    try:
        if not identity or identity != resource.get('assignment_identity'):
            raise ValueError('Resource identity changed; reload the board before verification.')
        for key in ('project', 'zone', 'tpu_name', 'accelerator'):
            if not isinstance(identity.get(key), str) or not re.fullmatch(r'[A-Za-z0-9._-]+', identity[key]):
                raise ValueError('Selected resource lacks a valid exact cloud identity.')
        cloud_attempted = True
        node = _describe(runner, identity)
        cloud_verified = True
        seen_at = now()
        database.record_resource_observation(rid, vm_state=node.get('state', 'UNKNOWN'),
            queued_resource_state='UNKNOWN', observed_at=seen_at, expected_identity=identity)
        if node.get('state') != 'READY':
            raise ValueError('Cloud TPU is not READY: ' + str(node.get('state', 'UNKNOWN')))
        expected = len(node['networkEndpoints'])
        result['workers_expected'] = expected
        context = begin_worker_observation(database, resource, workers_expected=expected,
                                           indexes=list(range(min(expected, MAX_VERIFY_WORKERS))))
        if context is None:
            raise ValueError('Resource identity or worker topology changed before worker verification.')
        family, devices = _topology(identity['accelerator'], expected)
        queue = database.queue(resource['queue'])
        remote = json.loads(queue['config_json']).get('remote', {})
        user = remote.get('user')
        if not isinstance(user, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]*', user):
            raise ValueError('Queue has no valid SSH user for read-only verification.')
        configured_key = key_path if key_path is not None else remote.get('ssh_key')
        key = Path(configured_key).expanduser() if configured_key else Path.home() / '.ssh/google_compute_engine'
        if configured_key and not key.is_absolute():
            key = Path(queue['config_path']).expanduser().parent / key
        key = key.absolute()
        if not key.is_file() or not key.with_name(key.name + '.pub').is_file():
            raise ValueError('Read-only verification needs the existing SSH private/public key; it will not create or publish one.')
        known_hosts = (Path(known_hosts_path).expanduser() if known_hosts_path is not None else
                       Path.home() / '.ssh/google_compute_known_hosts').absolute()
        aliases = _known_host_aliases(node, expected, known_hosts)
        # gcloud splits --ssh-flag values on whitespace. Its documented SSH
        # remainder preserves literal key paths, including spaces.
        hosts_option = 'UserKnownHostsFile="' + str(known_hosts).replace('\\', '\\\\').replace('"', '\\"') + '"'
        from jobman.board_capacity import capacity_script_sha256
        holder_hash = capacity_script_sha256(database, resource)
        source = _worker_source()

        def observe(index):
            request = {'index': index, 'family': family, 'devices_expected': devices,
                       'platform_profile': ('v5p-multihost-holder'
                                            if identity['accelerator'].startswith('v5p-') and expected > 1 else None),
                       'capacity_script_sha256': [holder_hash] if holder_hash else []}
            command = 'sudo -n python3 -c ' + shlex.quote(source) + ' ' + shlex.quote(json.dumps(request))
            args = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', user + '@' + identity['tpu_name'],
                    '--project=' + identity['project'], '--zone=' + identity['zone'], '--worker=' + str(index),
                    '--plain', '--quiet', '--ssh-key-file=' + str(key),
                    '--ssh-flag=-oBatchMode=yes', '--ssh-flag=-oConnectTimeout=10',
                    '--ssh-flag=-oStrictHostKeyChecking=yes', '--command=' + command,
                    '--', '-i', str(key), '-o', hosts_option,
                    '-o', 'HostKeyAlias=' + aliases[index], '-o', 'IdentitiesOnly=yes',
                    '-o', 'UpdateHostKeys=no']
            try:
                response = _run(runner, args, timeout=WORKER_TIMEOUT_SECONDS)
                value = json.loads(response.stdout)
                if not isinstance(value, dict) or value.get('index') != index:
                    raise ValueError('Worker response identity does not match the requested index.')
                return value
            except subprocess.TimeoutExpired:
                return {'index': index, 'observed_at': now(), 'error_code': 'SSH_TIMEOUT',
                        'error': f'Worker {index} SSH verification timed out after {WORKER_TIMEOUT_SECONDS} seconds.'}
            except (OSError, ValueError) as exc:
                return {'index': index, 'observed_at': now(), 'error_code': 'SSH_FAILED', 'error': str(exc)[:800]}

        with ThreadPoolExecutor(max_workers=expected) as executor:
            pending = [executor.submit(observe, index) for index in range(expected)]
            for future in as_completed(pending):
                workers.append(future.result())
        # Name reuse during the SSH wave must not attach old-node evidence to
        # a replacement with the same logical resource identifier.
        cloud_verified = False
        current = _describe(runner, identity)
        if (current.get('state') != 'READY' or str(current.get('id')) != str(node.get('id'))
                or current['createTime'] != node['createTime']
                or current['networkEndpoints'] != node['networkEndpoints']):
            raise ValueError('TPU identity or worker topology changed during verification.')
        cloud_verified = True
        if database.resource_observation_identity(rid) != identity:
            raise ValueError('Jobman resource generation changed during verification.')
        if not publish_worker_observations(database, rid, context, workers_expected=expected, workers=workers):
            raise ValueError('Worker observation could not be recorded for the current TPU identity.')
        result['workers_observed'] = sum(not worker.get('error') for worker in workers)
        errors = [str(worker['error']) for worker in workers if worker.get('error')]
        if errors:
            result['error'] = 'One or more workers could not be verified: ' + errors[0][:800]
        result['observed_at'] = min(worker['observed_at'] for worker in workers)
    except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as exc:
        result['error'] = (f'Cloud identity check timed out after {CLOUD_TIMEOUT_SECONDS} seconds; availability remains unverified.'
                           if isinstance(exc, subprocess.TimeoutExpired) else str(exc)[:1000])
        if identity and cloud_attempted and not cloud_verified:
            database.record_resource_observation(rid, vm_state='UNKNOWN', queued_resource_state='UNKNOWN',
                observed_at=now(), error='Read-only verification failed: ' + result['error'], expected_identity=identity)
    return result
