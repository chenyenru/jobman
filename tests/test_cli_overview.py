from types import SimpleNamespace
from click.testing import CliRunner
import pytest
from jobman.cli import cli
from jobman.cli_overview import capacity_state


def snapshot():
    return dict(generated_at=1000, experiments=[
        dict(experiment_id='current', title='Current training', lifecycle='ACTIVE',
             activity={'label':'Preparing','reason':'Restoring checkpoint'},
             progress={'completed':8,'total':100,'unit':'optimizer_steps','observed_at':800}),
        dict(experiment_id='old', title='Old experiment', lifecycle='ABANDONED'),
    ], capacity_status=dict(error=None, requests=[
        dict(request_name='replacement', region='us-east5', accelerator='v6e-32',
             action='replacement-waiting', cloud_state='WAITING_FOR_RESOURCES',
             freshness='fresh', observed_at=990, reason=''),
        dict(request_name='expired', region='us-east5', accelerator='v6e-32',
             action='monitor', cloud_state='ACTIVE', freshness='fresh', observed_at=100, reason=''),
    ]), dispatcher={'mode':'enabled','freshness':'fresh'})


@pytest.mark.parametrize('command', [['status'], ['board'], ['board','status']])
def test_compact_defaults_hide_history_and_keep_measured_age(monkeypatch,tmp_path,command):
    monkeypatch.setenv('JOBMAN_STATE_DIR',str(tmp_path))
    monkeypatch.setattr('jobman.board.load_registry',lambda p:SimpleNamespace(experiments=[1]))
    monkeypatch.setattr('jobman.board.build_snapshot',lambda *a,**kw:snapshot())
    result=CliRunner().invoke(cli,command)
    assert result.exit_code==0,result.output
    assert 'Current training' in result.output and 'Old experiment' not in result.output
    assert 'last measured 8/100 optimizer_steps · 3m ago' in result.output
    assert '1 waiting' in result.output and '1 unverified' in result.output
    assert '1 historical/inactive experiments hidden' in result.output


def test_capacity_details_use_replacement_name(monkeypatch,tmp_path):
    monkeypatch.setenv('JOBMAN_STATE_DIR',str(tmp_path))
    monkeypatch.setattr('jobman.cli._refresh_board',lambda *a,**kw:snapshot())
    result=CliRunner().invoke(cli,['board','capacity'])
    assert result.exit_code==0,result.output
    assert 'replacement' in result.output and 'waiting' in result.output
    assert 'expired' in result.output and 'unverified' in result.output


def test_future_or_expired_capacity_is_not_granted():
    for stamp in (100,1001):
        assert capacity_state(dict(freshness='fresh',observed_at=stamp,cloud_state='ACTIVE'),1000)=='unverified'


def test_capacity_updates_during_snapshot_are_not_marked_future(monkeypatch,tmp_path):
    monkeypatch.setenv('JOBMAN_STATE_DIR',str(tmp_path))
    value=snapshot()
    value['capacity_status']['read_at']=1010
    value['capacity_status']['requests']=[dict(request_name='recent',region='east',accelerator='v6e-8',action='monitor',cloud_state='ACTIVE',freshness='fresh',observed_at=1005,reason='')]
    monkeypatch.setattr('jobman.cli._refresh_board',lambda *a,**kw:value)
    result=CliRunner().invoke(cli,['board','capacity'])
    assert result.exit_code==0,result.output
    assert 'granted' in result.output and 'unverified' not in result.output


def test_fleet_includes_ready_tpus_outside_recovery_feed(monkeypatch, tmp_path):
    monkeypatch.setenv('JOBMAN_STATE_DIR', str(tmp_path))
    value = snapshot()
    value['resources'] = [
        dict(resource_id='unlisted-ready-tpu', region='us-east5', accelerator='v6e-32',
             vm_state='READY', cloud_freshness='fresh', cloud_observed_at=990,
             availability={'label': 'Idleness unverified'}),
        dict(resource_id='stale-tpu', region='us-east5', accelerator='v6e-32',
             vm_state='READY', cloud_freshness='fresh', cloud_observed_at=100,
             availability={'label': 'Idle'}),
        dict(resource_id='deleted-tpu', vm_state='NOT_FOUND'),
    ]
    monkeypatch.setattr('jobman.cli._refresh_board', lambda *a, **kw: value)
    result = CliRunner().invoke(cli, ['board'])
    assert result.exit_code == 0, result.output
    assert 'TPU fleet · 2 observed VMs' in result.output
    assert 'unlisted-ready-tpu' in result.output
    assert 'Idleness unverified' in result.output
    assert 'Unverified (last READY)' in result.output
    assert 'deleted-tpu' not in result.output
