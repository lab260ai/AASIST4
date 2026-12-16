#!/usr/bin/env python3
"""Train seven additional augmentation combinations on the original data."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_augmentation_experiments import write_env

STATE = ROOT / 'augmentation-experiments/runs/combinations_20261028'
JOBS = [
    {'number': 6, 'name': 'codec_waveform', 'codec': True, 'waveform': True, 'rawboost': False, 'specaugment': False},
    {'number': 7, 'name': 'codec_rawboost', 'codec': True, 'waveform': False, 'rawboost': True, 'specaugment': False},
    {'number': 8, 'name': 'codec_specaugment', 'codec': True, 'waveform': False, 'rawboost': False, 'specaugment': True},
    {'number': 9, 'name': 'all_without_codec', 'codec': False, 'waveform': True, 'rawboost': True, 'specaugment': True},
    {'number': 10, 'name': 'all_without_rawboost', 'codec': True, 'waveform': True, 'rawboost': False, 'specaugment': True},
    {'number': 11, 'name': 'all_without_specaugment', 'codec': True, 'waveform': True, 'rawboost': True, 'specaugment': False},
    {'number': 12, 'name': 'all_without_waveform', 'codec': True, 'waveform': False, 'rawboost': True, 'specaugment': True},
]


def overrides(job):
    model = 'w2v2x300m_2mlp_mlp_aasist' + ('_specaugment' if job['specaugment'] else '')
    return [f'model={model}', f"augmentations=experiments/{job['name']}",
            f"data.train_config.force_apply_codec={str(job['codec']).lower()}",
            f"data.train_config.force_apply_augs={str(job['waveform'] or job['rawboost']).lower()}",
            'data.train_config.train_single_csv=null', 'data.dev_config.val_csv_dir=null',
            'data.train_config.train_data_percent=100', 'train.max_epochs=10',
            'train.keep_best_only=true', 'train.early_stopping_patience_steps=50000',
            'val.training_steps_to_eval=25000', 'continue_from_checkpoint=null']


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(path)


def status(state, **values):
    values.update(state=state, updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    atomic_json(STATE / 'status.json', values)
    print(json.dumps(values), flush=True)


def main():
    os.chdir(ROOT); STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / '.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if Path(os.environ.get('CONDA_PREFIX', '')).name != 'antispoof3':
        raise RuntimeError('Activate conda antispoof3')
    result = subprocess.run(['bash', '-c', 'set -a; source "$1"; env -0', 'bash', str(STATE / 'source.env')],
                            capture_output=True, check=True)
    os.environ.update(dict(x.decode().split('=', 1) for x in result.stdout.split(b'\0') if x))
    from huggingface_hub import snapshot_download
    status('checking_pretrained_cache')
    snapshot = snapshot_download('facebook/wav2vec2-xls-r-300m', local_files_only=True,
                                 cache_dir='/data/home/maslov/.cache/huggingface/hub',
                                 allow_patterns=['config.json', 'preprocessor_config.json', 'pytorch_model.bin'])
    if not (Path(snapshot) / 'pytorch_model.bin').is_file():
        raise FileNotFoundError('Cached 300M pretrained weights are missing')
    atomic_json(STATE / 'experiments.json', JOBS)
    atomic_json(STATE / 'protocol.json', {
        'model_id': 'facebook/wav2vec2-xls-r-300m', 'model_revision': Path(snapshot).name,
        'training_sources': 52, 'validation_sources': 9, 'train_batch_size_per_gpu': 32,
        'validation_batch_size_per_gpu': 32, 'gradient_accumulation_steps': 1, 'max_epochs': 10,
        'validation_interval': 25000, 'early_stopping_patience_steps': 50000,
        'keep_best_only': True, 'audio_shape_fix': 'opt-in safe_audio_shapes=true for this series',
        'codec_prob': 0.6, 'use_orig_audio_prob': 0.7, 'transform_prob': 0.2,
        'code_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
                       ('data/augmentations.py', 'scripts/run_augmentation_combinations.py',
                        'train/train.py', 'train/trainer.py', 'configs/accelerate_config.yaml')},
    })
    for index, job in enumerate(JOBS):
        complete = STATE / f"{job['number']:02d}.completed.json"
        if complete.exists():
            if json.loads(complete.read_text())['job'] != job:
                raise RuntimeError(f'Completed experiment definition differs: {complete}')
            continue
        name = f"augmentation_w2v2x300m_{job['number']:02d}_{job['name']}"
        envfile = STATE / f"{job['number']:02d}.env"
        updates = {'PROJECT_ROOT': ROOT, 'WANDB_RUN_NAME': name, 'MLOP_RUN': name,
                   'MAX_EPOCHS': 10, 'TRAIN_STEPS_TO_EVAL': 25000, 'EARLY_STOPPING_PATIENCE_STEPS': 50000,
                   'EVAL_AFTER_EPOCH': 'false', 'EVAL_FIRST': 'false', 'TRAIN_SINGLE_CSV': '', 'VAL_CSV_DIR': '',
                   'TRAIN_BATCH_SIZE': 32, 'VAL_BATCH_SIZE': 32, 'GRADIENT_ACCUMULATION_STEPS': 1}
        write_env(STATE / 'source.env', envfile, updates)
        write_env(ROOT / '.env', ROOT / '.env', {'WANDB_RUN_NAME': name, 'MLOP_RUN': name,
                  'MAX_EPOCHS': 10, 'TRAIN_STEPS_TO_EVAL': 25000, 'EARLY_STOPPING_PATIENCE_STEPS': 50000})
        env = os.environ.copy(); env['ENV_FILE_PATH'] = str(envfile)
        logfile = STATE / f"{job['number']:02d}.log"
        started = time.time(); existing = set((ROOT / 'outputs' / name).glob('run_*'))
        values = {'experiment': job['number'], 'profile': job['name'], 'run_name': name,
                  'queue_position': index + 1, 'queue_length': len(JOBS), 'log': str(logfile)}
        status('starting', **values)
        with logfile.open('a') as log:
            process = subprocess.Popen(['./train/train.sh', *overrides(job)], cwd=ROOT, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                outputs = sorted(set((ROOT / 'outputs' / name).glob('run_*')) - existing)
                if outputs:
                    values['output_directory'] = str(outputs[-1])
                    best = outputs[-1] / 'checkpoints/best.json'
                    if best.exists():values['best'] = json.loads(best.read_text())
                status('running', pid=process.pid, **values)
                time.sleep(30)
            if process.returncode:
                raise RuntimeError(f"{name} exited {process.returncode}; see {logfile}")
        atomic_json(complete, {'job': job, 'run_name': name, 'started_at': started,
                              'completed_at': time.time(), **values})
    status('complete', experiments=len(JOBS))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if STATE.exists():status('failed', error=str(exc))
        raise
