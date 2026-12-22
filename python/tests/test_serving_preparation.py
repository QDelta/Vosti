"""Check the serving workload and trial presets without starting a server."""
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from scripts.serving_benchmark import prepare


PRESETS = (
    ('multi-session-replay', ['--stack-root', '/stack', '--checkpoint', prepare.CHECKPOINTS[0].key,
                             '--mode', 'vosti-padded-graph']),
    ('pilot', ['--stack-root', '/stack']),
    ('multi-workloads', []),
    ('phase-workloads', []),
    ('multi-trials', ['--stack-root', '/stack', '--workloads', '/workloads']),
    ('phase-trials', ['--stack-root', '/stack', '--workloads', '/workloads']),
    ('capacity-trials', ['--root', str(prepare.ROOT), '--stack-root', '/stack', '--build', '/build']),
)


@pytest.mark.parametrize('preset, options', PRESETS)
def test_dispatch_uses_the_selected_preset_without_work(monkeypatch, tmp_path, preset, options):
    handler = Mock()
    monkeypatch.setattr(prepare, '_' + preset.replace('-', '_'), handler)
    output = tmp_path / 'new'
    prepare.main([preset, *options, '--output', str(output)])
    handler.assert_called_once()
    args, parser = handler.call_args.args
    assert args.preset == preset and args.output == output
    assert parser is args.command_parser
    assert not output.exists()


def test_phase_trials_use_the_workload_matrix(monkeypatch, tmp_path):
    cells = prepare.phase_cells()
    records = [dict(cell=cell, workload=f'{index}.json') for index, cell in enumerate(cells)]
    index = tmp_path / 'index.json'
    index.write_text(json.dumps(dict(records=records)))
    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained', Mock())
    monkeypatch.setattr(prepare, 'validate_jobs', Mock())
    monkeypatch.setattr(prepare.subprocess, 'check_output', Mock(return_value='revision'))
    args = ['phase-trials', '--stack-root', '/stack', '--workloads', str(tmp_path), '--output']
    prepare.main([*args, str(tmp_path / 'complete')])
    plan = json.loads((tmp_path / 'complete' / 'plan.json').read_text())
    assert plan['cell_count'] == len(cells) * len(prepare.EXECUTION_CONFIGS)

    # Keep the total unchanged but move one job to a different checkpoint.
    records[0]['cell']['checkpoint'] = records[-1]['cell']['checkpoint']
    index.write_text(json.dumps(dict(records=records)))
    with pytest.raises(ValueError, match='workloads per checkpoint'):
        prepare.main([*args, str(tmp_path / 'miscounted')])


@pytest.mark.parametrize('preset, options', PRESETS)
def test_existing_output_is_never_overwritten(tmp_path, preset, options):
    sentinel = tmp_path / 'keep'
    sentinel.write_text('previous run')
    with pytest.raises(FileExistsError):
        prepare.main([preset, *options, '--output', str(tmp_path)])
    assert sentinel.read_text() == 'previous run'
    assert list(tmp_path.iterdir()) == [sentinel]


@pytest.mark.parametrize('preset, options', PRESETS)
def test_help_outside_checkout_without_pythonpath(tmp_path, preset, options):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
    env.pop('PYTHONPATH', None)
    result = subprocess.run([sys.executable, str(prepare.ROOT / 'scripts/serving_benchmark/prepare.py'),
        preset, '--help'], cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    assert '--output' in result.stdout


def test_pilot_replay_cannot_silently_add_phase_work(tmp_path):
    output = tmp_path / 'new'
    with pytest.raises(SystemExit) as error:
        prepare.main(['pilot', '--stack-root', '/stack', '--output', str(output),
                      '--replay-jobs', '/saved/jobs.json', '--phase-screen'])
    assert error.value.code == 2
    assert not output.exists()


def test_missing_or_unknown_preset_is_rejected():
    for argv in ([], ['unknown']):
        with pytest.raises(SystemExit) as error:
            prepare.main(argv)
        assert error.value.code == 2
