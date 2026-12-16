#!/usr/bin/env python3
"""Sequential, resumable test-subset evaluation for all 36 completed experiments."""
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('training_runner', ROOT / 'scripts/run_architecture_experiments.py')
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)
STATE = ROOT / 'tts-architecture-experiments/test_evaluation'


def selected_checkpoints():
    result = []
    sequence = ROOT / 'tts-architecture-experiments/runs/sequence_20260905'
    for number in range(1, 37):
        completion = json.loads((sequence / f'{number:02d}.completed.json').read_text())
        name = completion['run_name']
        candidates = list((ROOT / 'outputs' / name).glob('*/checkpoints/best.json'))
        if len(candidates) != 1:
            raise ValueError(f'{name}: expected one best.json, found {len(candidates)}')
        metadata = json.loads(candidates[0].read_text())
        checkpoint = candidates[0].parent / metadata['checkpoint']
        if not (checkpoint / 'pytorch_model_fsdp.bin').is_file():
            raise FileNotFoundError(checkpoint)
        result.append({'experiment': number, 'run_name': name, 'checkpoint': str(checkpoint)})
    return result


def update_tables(jobs):
    all_rows, matrix_rows, subsets = [], [], set()
    for job in jobs:
        path = STATE / f"{job['experiment']:02d}" / 'results.json'
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        matrix = {'experiment': job['experiment'], 'run_name': job['run_name']}
        for row in result['metrics']:
            subsets.add(row['subset'])
            all_rows.append({**job, **row})
            matrix[row['subset']] = row['eer_percent']
        matrix_rows.append(matrix)
    for name, rows, columns in [
        ('metrics.csv', all_rows, list(all_rows[0]) if all_rows else []),
        ('eer_matrix.csv', matrix_rows, ['experiment', 'run_name'] + sorted(subsets))]:
        if not rows:
            continue
        temp = STATE / (name + '.tmp')
        with temp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(STATE / name)


def main():
    os.chdir(ROOT)
    STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def status(**values):
        values['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        (STATE / 'status.json').write_text(json.dumps(values, indent=2))
        print(json.dumps(values), flush=True)
    try:
        jobs = selected_checkpoints()
        (STATE / 'experiments.json').write_text(json.dumps(jobs, indent=2))
        status(state='preparing_test')
        test_root = ROOT / 'tts-architecture-experiments/test'
        prepared = STATE / 'prepared'
        existence, counts = {}, {}
        for source in sorted(test_root.rglob('*.csv')):
            if source == test_root / 'bonafide.csv':
                continue
            counts[source.relative_to(test_root).as_posix()] = training.prepare(
                source, prepared / source.relative_to(test_root), '/data/additional/DATASETS/audio', existence)
        rows, groups = training.manifest.validation_manifest(prepared)
        digest = hashlib.sha256(json.dumps([rows, groups], sort_keys=True).encode()).hexdigest()
        (STATE / 'test_manifest.json').write_text(json.dumps(
            {'sha256': digest, 'unique_samples': len(rows), 'subsets': counts}, indent=2))
        for job in jobs:
            output = STATE / f"{job['experiment']:02d}"
            complete = output / 'completed.json'
            signature = {**job, 'test_manifest_sha256': digest,
                         'protocol': 'existing_EvalDataset_per_subset_v1'}
            if complete.exists() and json.loads(complete.read_text()) == signature:
                print(f"Skipping completed evaluation {job['experiment']:02d}", flush=True)
                continue
            output.mkdir(exist_ok=True)
            status(state='running', **job)
            with (output / 'evaluation.log').open('a') as log:
                result = subprocess.run(['./evaluation/eval_architecture.sh', job['checkpoint'],
                                         str(prepared), str(output)], stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Evaluation {job['experiment']:02d} exited {result.returncode}; see {output / 'evaluation.log'}")
            if not (output / 'results.json').exists():
                raise RuntimeError('Evaluator returned without producing results')
            complete.write_text(json.dumps(signature, indent=2))
            update_tables(jobs)
        update_tables(jobs)
        status(state='complete', experiments=len(jobs))
    except BaseException as exc:
        status(state='blocked', error=str(exc))
        raise


if __name__ == '__main__':
    main()
