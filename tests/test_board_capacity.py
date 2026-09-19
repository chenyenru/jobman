import hashlib
from pathlib import Path

import pytest

from jobman.board_capacity import capacity_script_sha256, safe_capacity_script


FIXTURES = Path(__file__).parent / 'fixtures/board_capacity'


@pytest.mark.parametrize('name', ['retry-hold.sh', 'regional-hold.sh', 'managed-hold.sh'])
def test_known_capacity_templates_have_only_checks_metadata_and_sleep(name):
    assert safe_capacity_script((FIXTURES / name).read_bytes())


@pytest.mark.parametrize('injection', [
    'trap "python train.py" USR1', 'eval "$COMMAND"', 'python train.py &',
    'echo "$(python train.py)"', 'echo "`python train.py`"', 'source /tmp/workload.sh',
    'sleep 1; python train.py', 'export BASH_ENV=/tmp/workload.sh',
    'bucket_location=$(gcloud storage ls gs://bucket)', 'function sleep(){ python train.py; }',
    'echo "${X:=$(python train.py)}"', 'echo "$[VARIABLE]"', 'exec /home/user/train',
])
def test_workload_or_dynamic_shell_construct_never_receives_capacity_proof(injection):
    code = (FIXTURES / 'managed-hold.sh').read_text().replace('while true; do', injection + '\nwhile true; do')
    assert not safe_capacity_script(code.encode())


def test_trailing_work_and_finite_wait_are_not_capacity_loops():
    assert not safe_capacity_script(b'#!/bin/bash\nsleep 300\n')
    code = (FIXTURES / 'managed-hold.sh').read_bytes()
    assert not safe_capacity_script(code + b'python train.py\n')


class Database:
    def __init__(self, root):
        self.root = root
        self.snapshot = root / 'jobs/hold-job/input'
        self.role = None
        self.current_resource = 'q:0'
        self.snapshot.mkdir(parents=True)
        (self.snapshot / 'run.sh').write_bytes((FIXTURES / 'managed-hold.sh').read_bytes())

    def experiment_jobs(self):
        return [{'job_id': 'hold-job', 'role': self.role}] if self.role else []

    def jobs(self, **kwargs):
        return [{'snapshot_dir': str(self.snapshot), 'current_resource': self.current_resource}]


@pytest.mark.parametrize('case', ['normal', 'explicit-capacity', 'workload-role', 'wrong-owner', 'symlink', 'unexpected-snapshot'])
def test_capacity_proof_is_bound_to_current_exact_local_job_snapshot(tmp_path, case):
    db = Database(tmp_path)
    resource = {'resource_id': 'q:0', 'job_id': 'hold-job'}
    if case == 'explicit-capacity': db.role = 'CAPACITY_REQUEST'
    if case == 'workload-role': db.role = 'WORKLOAD'
    if case == 'wrong-owner': db.current_resource = 'q:1'
    if case == 'symlink':
        target = tmp_path / 'elsewhere'
        target.write_bytes((db.snapshot / 'run.sh').read_bytes())
        (db.snapshot / 'run.sh').unlink()
        (db.snapshot / 'run.sh').symlink_to(target)
    if case == 'unexpected-snapshot': db.snapshot = tmp_path / 'elsewhere'
    digest = capacity_script_sha256(db, resource)
    if case in {'normal', 'explicit-capacity'}:
        assert digest == hashlib.sha256((FIXTURES / 'managed-hold.sh').read_bytes()).hexdigest()
    else:
        assert digest is None
