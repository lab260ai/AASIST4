#!/usr/bin/env python3
"""Run five augmentation ablations on the original train/dev datasets."""
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'augmentation-experiments' / 'runs' / 'sequence_20260925'
JOBS = [
    {'number': 1, 'name': 'no_augmentations', 'eval_after_epoch': 'true', 'validation_interval': 1000, 'augmentation': 'experiments/no_augmentations',
     'model': 'w2v2x300m_2mlp_mlp_aasist', 'codec': False, 'waveform': False},
    {'number': 2, 'name': 'codec_only', 'eval_after_epoch': 'false', 'validation_interval': 25000, 'augmentation': 'experiments/codec_only',
     'model': 'w2v2x300m_2mlp_mlp_aasist', 'codec': True, 'waveform': False},
    {'number': 3, 'name': 'waveform_only', 'eval_after_epoch': 'false', 'validation_interval': 25000, 'augmentation': 'experiments/waveform_only',
     'model': 'w2v2x300m_2mlp_mlp_aasist', 'codec': False, 'waveform': True},
    {'number': 4, 'name': 'rawboost_only', 'eval_after_epoch': 'false', 'validation_interval': 25000, 'augmentation': 'experiments/rawboost_only',
     'model': 'w2v2x300m_2mlp_mlp_aasist', 'codec': False, 'waveform': True},
    {'number': 5, 'name': 'spectrogram_only', 'eval_after_epoch': 'false', 'validation_interval': 25000, 'augmentation': 'experiments/spectrogram_only',
     'model': 'w2v2x300m_2mlp_mlp_aasist_specaugment', 'codec': False, 'waveform': False},
]


def write_env(source, destination, updates):
    lines = source.read_text().splitlines()
    found = set()
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if not stripped or stripped.startswith('#') or '=' not in line:
            continue
        key = line.split('=', 1)[0].removeprefix('export ').strip()
        if key in updates:
            lines[i] = f'{key}={shlex.quote(str(updates[key]))}'
            found.add(key)
    lines.extend(f'{key}={shlex.quote(str(value))}' for key, value in updates.items() if key not in found)
    destination.write_text('\n'.join(lines) + '\n')
    os.chmod(destination, 0o600)


def main():
    os.chdir(ROOT)
    STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = STATE / 'status.json'
    def status(**values):
        values['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        status_path.write_text(json.dumps(values, indent=2) + '\n')
        print(json.dumps(values), flush=True)
    try:
        if Path(os.environ.get('CONDA_PREFIX', '')).name != 'antispoof3':
            raise RuntimeError('Activate conda antispoof3 before running this script')
        (STATE / 'experiments.json').write_text(json.dumps(JOBS, indent=2) + '\n')
        for job in JOBS:
            completed = STATE / f"{job['number']:02d}.completed.json"
            if completed.exists():
                print(f"Skipping completed {job['name']}", flush=True)
                continue
            run_name = f"augmentation_w2v2x300m_{job['number']:02d}_{job['name']}"
            env_path = STATE / f"{job['number']:02d}.env"
            write_env(ROOT / '.env', env_path, {
                'MAX_EPOCHS': 10,
                'TRAIN_STEPS_TO_EVAL': job['validation_interval'],
                'EVAL_AFTER_EPOCH': job['eval_after_epoch'],
                'EARLY_STOPPING_PATIENCE_STEPS': 50000,
                'WANDB_RUN_NAME': run_name,
                'MLOP_RUN': run_name,
                # Empty values disable prior architecture CSV overrides through oc.env.
                'TRAIN_SINGLE_CSV': '',
                'VAL_CSV_DIR': '',
            })
            overrides = [
                f"model={job['model']}",
                f"augmentations={job['augmentation']}",
                f"data.train_config.force_apply_codec={str(job['codec']).lower()}",
                f"data.train_config.force_apply_augs={str(job['waveform']).lower()}",
                'data.train_config.train_single_csv=null',
                'data.dev_config.val_csv_dir=null',
                'train.early_stopping_patience_steps=50000',
            ]
            status(state='running', experiment=job['number'], profile=job['name'], run_name=run_name)
            env = os.environ.copy()
            env['ENV_FILE_PATH'] = str(env_path)
            with (STATE / f"{job['number']:02d}.log").open('a') as log:
                result = subprocess.run(['./train/train.sh', *overrides], cwd=ROOT, env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Experiment {job['number']:02d} exited {result.returncode}")
            completed.write_text(json.dumps({'run_name': run_name, 'completed_at': time.time()}, indent=2))
        status(state='complete', experiments=len(JOBS))
    except BaseException as exc:
        status(state='blocked', error=str(exc))
        raise


if __name__ == '__main__':
    main()
