"""Explicit live HF smoke using only generated toy optimizer checkpoints.

Does not use TPUs, GCS, private data, or existing experiment repositories.
Leaves its small public test repository and a local JSON evidence report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import uuid

from jobman.hf_transfer import (
    download_checkpoint, publish_checkpoint, resolve_attempt_checkpoint,
    resolve_latest_checkpoint,
)


def train_to(step):
    rng = random.Random(42)
    state = dict(step=0, weight=1.0, momentum=0.0)
    advance(state, rng, step)
    return state, rng


def advance(state, rng, count=1):
    for _ in range(count):
        target = rng.random() + state['step'] * 0.001
        state['momentum'] = 0.9 * state['momentum'] + state['weight'] - target
        state['weight'] -= 0.01 * state['momentum']
        state['step'] += 1


def write_snapshot(root, experiment_id, step, *, resumable=True):
    state, rng = train_to(step)
    files = {
        'model.json': ('model', dict(weight=state['weight'])),
        'optimizer.json': ('optimizer', dict(momentum=state['momentum'])),
        'rng.json': ('rng', rng.getstate()),
        'progress.json': ('data_progress', dict(step=state['step'])),
    }
    if not resumable:
        files = {'model.json': files['model.json']}
    root.mkdir(parents=True)
    entries = []
    for name, (role, data) in files.items():
        payload = json.dumps(data, sort_keys=True).encode()
        (root / name).write_bytes(payload)
        entries.append(dict(path=name, role=role, size=len(payload),
                            sha256=hashlib.sha256(payload).hexdigest()))
    return dict(version=1, public=True, experiment_id=experiment_id,
                checkpoint_id=f'step-{step}', step=step, resumable=resumable, files=entries)


def tuple_tree(value):
    return tuple(tuple_tree(v) for v in value) if isinstance(value, list) else value


def restore_and_advance(path, step):
    def read(name):
        return json.loads((path / name).read_text())
    assert read('manifest.json')['step'] == step
    state = {**read('model.json'), **read('optimizer.json'), **read('progress.json')}
    rng = random.Random()
    rng.setstate(tuple_tree(read('rng.json')))
    assert state['step'] == step
    advance(state, rng)
    expected, expected_rng = train_to(step + 1)
    assert state == expected, 'resumed optimizer diverged from uninterrupted training'
    assert rng.getstate() == expected_rng.getstate(), 'RNG progression diverged'
    return dict(restored_step=step, measured_next_step=state['step'],
                matches_uninterrupted=True)


def check_interrupted_publication(root, experiment_id, selector):
    from huggingface_hub import HfApi

    reached_commit = []
    class InterruptedAPI(HfApi):
        def create_commit(self, **kwargs):
            reached_commit.append(True)
            raise OSError("injected interruption before commit")

    before = resolve_latest_checkpoint(selector)
    manifest = write_snapshot(root, experiment_id, 40)
    try:
        publish_checkpoint(root, manifest, api=InterruptedAPI(endpoint="https://huggingface.co"))
    except OSError as exc:
        assert str(exc) == "injected interruption before commit"
    else:
        raise AssertionError("interrupted publication returned a reference")
    assert reached_commit == [True]
    assert resolve_latest_checkpoint(selector) == before
    return dict(injected_failure=True, latest_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live-public-hub', action='store_true', required=True,
                        help='Explicitly publish generated synthetic files to a new public repo')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    experiment_id = 'hf-transfer-test-' + uuid.uuid4().hex[:12]
    report = dict(experiment_id=experiment_id, started_at=time.time(), checks=[],
                  uses_real_huggingface=True, uses_tpu=False, synthetic_data_only=True)
    def save():
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, sort_keys=True))
    def check(name, **details):
        report['checks'].append(dict(name=name, passed=True, **details))
        save()
        print(json.dumps(report['checks'][-1]), flush=True)
    try:
        source = args.output / 'source-10'
        manifest = write_snapshot(source, experiment_id, 10)
        first = publish_checkpoint(source, manifest)
        report['repo_url'] = 'https://huggingface.co/' + first['repo_id']
        report['publications'] = [first]
        selector = dict(mode='latest', repo_id=first['repo_id'], experiment_id=experiment_id)
        (args.output / 'selector.json').write_text(json.dumps(selector, indent=2))
        receipt = args.output / 'attempt-1' / 'checkpoint-selection.json'
        initial = resolve_attempt_checkpoint(selector, receipt)
        assert initial == first
        for worker in range(2):
            directory = download_checkpoint(initial, args.output / f'worker-{worker}')
            check(f'initial-worker-{worker}', **restore_and_advance(directory, 10))

        source = args.output / 'source-20'
        manifest = write_snapshot(source, experiment_id, 20)
        second = publish_checkpoint(source, manifest)
        report['publications'].append(second)
        assert resolve_attempt_checkpoint(selector, receipt) == initial
        check('same-attempt-stays-consistent', revision=initial['revision'])
        newer = resolve_attempt_checkpoint(selector, args.output / 'attempt-2' / 'checkpoint-selection.json')
        assert newer == second
        for worker in range(2):
            directory = download_checkpoint(newer, args.output / f'worker-{worker}')
            check(f'retry-worker-{worker}', **restore_and_advance(directory, 20))

        check('interrupted-publication-keeps-latest', **check_interrupted_publication(
            args.output / 'source-40-interrupted', experiment_id, selector))

        source = args.output / 'source-30-corrupt'
        manifest = write_snapshot(source, experiment_id, 30)
        (source / 'optimizer.json').write_text('intentionally truncated synthetic checkpoint')
        try:
            publish_checkpoint(source, manifest)
        except ValueError as exc:
            assert 'integrity' in str(exc)
        else:
            raise AssertionError('corrupt checkpoint was published')
        assert resolve_latest_checkpoint(selector) == newer
        check('corrupt-publication-rejected-latest-unchanged')

        source = args.output / 'source-15-late'
        manifest = write_snapshot(source, experiment_id, 15)
        report['publications'].append(publish_checkpoint(source, manifest))
        latest = resolve_latest_checkpoint(selector)
        directory = download_checkpoint(latest, args.output / 'worker-0')
        check('late-older-upload-does-not-roll-back', **restore_and_advance(directory, 20))

        source = args.output / 'source-25-model-only'
        manifest = write_snapshot(source, experiment_id, 25, resumable=False)
        report['publications'].append(publish_checkpoint(source, manifest))
        latest = resolve_latest_checkpoint(selector)
        directory = download_checkpoint(latest, args.output / 'worker-1')
        check('newer-model-only-upload-is-not-a-resume-candidate', **restore_and_advance(directory, 20))
        report['status'] = 'PASSED'
    except Exception as exc:
        report['status'] = 'FAILED'
        report['error_type'] = type(exc).__name__
        # Avoid persisting arbitrary SDK exception messages/response headers.
        raise
    finally:
        report['finished_at'] = time.time()
        save()
    print('Evidence:', args.output / 'report.json', flush=True)
    print('Public synthetic repo:', report['repo_url'], flush=True)


if __name__ == '__main__':
    main()
