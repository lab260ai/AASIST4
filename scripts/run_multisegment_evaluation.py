#!/usr/bin/env python3
"""Sequential multi-segment evaluation, with probes and restartable score chunks."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scripts.run_augmentation_evaluation import source_environment
from utils.formating import format_label
from evaluation.multisegment_results import aggregate_model, update_tables, atomic_json

STATE = ROOT / 'multi-segment-evaluation'
JOBS = [
    {'model': '600m', 'run': 'w2v_bert2_weighted_2mlp_mlp_plus_aasist/run_2026-05-05_19-37-35', 'checkpoint_name': 'step_50000.pt'},
    {'model': '1b', 'run': 'w2v2_omni_1b_weighted/run_2026-06-15_16-38-17', 'checkpoint_name': 'step_30000.pt'},
    {'model': '3b', 'run': 'w2v2_omni_3b_weighted/run_2026-07-06_17-36-13', 'checkpoint_name': 'step_120000.pt'},
]


def selected_jobs():
    result = []
    for job in JOBS:
        checkpoint = ROOT / 'outputs' / job['run'] / 'checkpoints' / job['checkpoint_name']
        weights = checkpoint / 'pytorch_model_fsdp.bin'
        cfg = checkpoint.parent.parent / '.hydra/config.yaml'
        if not weights.is_file() or not cfg.is_file():
            raise FileNotFoundError(checkpoint)
        result.append({**job, 'checkpoint': str(checkpoint),
                       'weights_size': weights.stat().st_size, 'weights_mtime_ns': weights.stat().st_mtime_ns,
                       'model_config_sha256': hashlib.sha256(cfg.read_bytes()).hexdigest()})
    return result


def prepare_manifest(seed, mode):
    snapshot_path = ROOT / 'augmentation-experiments/test_evaluation/test_manifest.json'
    snapshot = json.loads(snapshot_path.read_text())
    settings = snapshot['evaluation_config']['data']
    if settings['use_tta'] or settings['window_slicing']:
        raise ValueError('Expected the same single-window, no-TTA audio protocol')
    crops = {'window_size': settings['window_size'], 'sr': settings['sr'],
             'seed': seed, 'count': 32, 'mode': mode}
    sources = ['evaluation/multisegment_data.py', 'evaluation/multisegment_evaluation.py',
               'utils/audio_utils.py', 'utils/formating.py', 'models/wrappers.py',
               'models/ssl_encoders/w2v_bert_2.py', 'models/ssl_encoders/omniasr.py']
    protocol = {'source_manifest_sha256': hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
                'crop_settings': crops, 'chunk_size': 256, 'precision': 'bf16_parameters_and_autocast',
                'protocol_source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}}
    for dataset in snapshot['datasets']:
        if hashlib.sha256(Path(dataset['annot_path']).read_bytes()).hexdigest() != dataset['sha256']:
            raise ValueError(f"{dataset['subset']}: test CSV changed since the previous evaluation")
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    path = STATE / 'manifest.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old['sha256'] != signature:
            raise ValueError('Protocol changed; use a fresh output directory instead of mixing scores')
        return old
    metadata = STATE / 'metadata'
    metadata.mkdir(exist_ok=True)
    database = metadata / 'audios.sqlite'
    database_temp = metadata / 'audios.sqlite.tmp'
    if database_temp.exists():
        database_temp.unlink()
    conn = sqlite3.connect(database_temp)
    conn.execute('CREATE TABLE audios (audio_index INTEGER PRIMARY KEY, audio_path TEXT UNIQUE NOT NULL)')
    lookup, datasets = {}, []
    with (metadata / 'audios.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['audio_index', 'audio_path'])
        for dataset in snapshot['datasets']:
            frame = pd.read_csv(dataset['annot_path'], usecols=['audio_path', 'label'])
            labels = frame.label.map(format_label)
            if frame.audio_path.isna().any() or labels.isna().any() or not labels.isin([0, 1]).all():
                raise ValueError(f"{dataset['subset']}: invalid paths or labels")
            indices = np.empty(len(frame), dtype=np.int64)
            additions = []
            for pos, audio_path in enumerate(frame.audio_path):
                if audio_path not in lookup:
                    index = len(lookup)
                    lookup[audio_path] = index
                    additions.append((index, audio_path))
                    writer.writerow([index, audio_path])
                indices[pos] = lookup[audio_path]
            conn.executemany('INSERT INTO audios VALUES (?,?)', additions)
            conn.commit()
            membership = metadata / (dataset['subset'] + '.npz')
            np.savez(membership, audio_indices=indices, labels=labels.to_numpy(dtype=np.int8))
            datasets.append({**dataset, 'membership_path': str(membership)})
            print(json.dumps({'prepared_subset': dataset['subset'], 'rows': len(frame),
                              'unique_audio_so_far': len(lookup)}), flush=True)
    conn.close()
    database_temp.replace(database)
    manifest = {**protocol, 'sha256': signature, 'unique_audio_count': len(lookup),
                'audio_database': str(database), 'datasets': datasets,
                'original_evaluation_config': snapshot['evaluation_config'],
                'score_columns': ['score_spoof', 'score_bonafide'], 'counts': [1, 2, 4, 8, 16, 32]}
    atomic_json(path, manifest)
    return manifest


def run_job(job, manifest, signature, probe, devices, status):
    output = STATE / job['model']
    output.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1',
               WANDB_RUN_NAME=f"multisegment_{job['model']}_32", MLOP_RUN=f"multisegment_{job['model']}_32")
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               f'--nproc_per_node={devices}', str(ROOT / 'evaluation/multisegment_evaluation.py'),
               '--checkpoint', job['checkpoint'], '--manifest', str(STATE / 'manifest.json'),
               '--output', str(output), '--signature', signature]
    if probe:
        command.append('--probe-only')
    log_path = output / ('probe.log' if probe else 'evaluation.log')
    with log_path.open('a') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                values = {'state': 'probing' if probe else 'running', 'model': job['model'],
                          'log': str(log_path), 'unique_audio_total': manifest['unique_audio_count']}
                if probe:
                    values['ready_gpus'] = len(list(output.glob('batch_tuning.rank*.json')))
                else:
                    progress = [json.loads(p.read_text()) for p in output.glob('progress.rank*.json')]
                    values['completed_audio'] = sum(p.get('completed_audio', 0) for p in progress)
                    values['completed_percent'] = round(100 * values['completed_audio'] / manifest['unique_audio_count'], 3)
                    values['gpu_batch_sizes'] = {p['rank']: p.get('selected_batch_size') for p in progress}
                status(**values)
                result = process.poll()
                if result is not None:
                    if result:
                        raise RuntimeError(f"{job['model']} {'probe' if probe else 'evaluation'} failed ({result}); see {log_path}")
                    break
                time.sleep(15)
        except BaseException:
            if process.poll() is None:
                import signal
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()
            raise
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=20261004)
    parser.add_argument('--crop-mode', choices=['random', 'uniform'], default='random')
    parser.add_argument('--devices', type=int, default=6)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--probe-only', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    STATE.mkdir(exist_ok=True)
    lock = (STATE / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def status(**values):
        values['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        atomic_json(STATE / 'status.json', values)
        print(json.dumps(values), flush=True)
    try:
        if Path(os.environ.get('CONDA_PREFIX', '')).name != 'antispoof3':
            raise RuntimeError('Activate conda antispoof3')
        source_environment()
        status(state='preparing', skipped_models=['300m'])
        jobs = selected_jobs()
        atomic_json(STATE / 'experiments.json', {'jobs': jobs, 'skipped': {'300m': 'No checkpoint supplied'}})
        manifest = prepare_manifest(args.seed, args.crop_mode)
        update_tables(STATE, jobs, manifest)
        signatures = {j['model']: hashlib.sha256(json.dumps({'job': j, 'manifest': manifest['sha256']}, sort_keys=True).encode()).hexdigest() for j in jobs}
        if args.prepare_only:
            status(state='prepared', unique_audio=manifest['unique_audio_count'])
            return
        # Verify all three models and measure memory before committing the GPUs to the long queue.
        for job in jobs:
            run_job(job, manifest, signatures[job['model']], True, args.devices, status)
        if args.probe_only:
            status(state='probes_complete', models=len(jobs))
            return
        for job in jobs:
            signature = signatures[job['model']]
            output = STATE / job['model']
            complete = output / 'completed.json'
            if complete.exists() and json.loads(complete.read_text())['signature'] == signature:
                print(f"Skipping completed {job['model']}", flush=True)
                continue
            run_job(job, manifest, signature, False, args.devices, status)
            status(state='aggregating', model=job['model'])
            aggregate_model(output, manifest, signature)
            atomic_json(complete, {'signature': signature, 'completed_at': time.time()})
            update_tables(STATE, jobs, manifest)
        status(state='complete', models=len(jobs), skipped_models=['300m'], datasets=len(manifest['datasets']))
    except BaseException as exc:
        status(state='failed', error=str(exc))
        raise


if __name__ == '__main__':
    main()
