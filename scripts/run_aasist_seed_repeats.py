#!/usr/bin/env python3
"""Four independent full-finetuning runs: AASIST1/AASIST4 x seeds 42/43."""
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

STATE = ROOT / 'model-experiments/aasist_seed_repeats_20261121'
MODELS = {
    'aasist1': {'config': 'aasist1_xlsr300m', 'model_id': 'facebook/wav2vec2-xls-r-300m',
                'cache': '/data/home/maslov/.cache/huggingface',
                'revision': '1a640f32ac3e39899438a2931f9924c02f080a54',
                'architecture': 'Classic SSL-AASIST: linear 1024->128, residual CNN, original two graph paths'},
    'aasist4': {'config': 'aasist4_w2vbert_weighted', 'model_id': 'facebook/w2v-bert-2.0',
                'cache': str(ROOT / 'local/checkpoints/huggingface_ssl_adaptation'),
                'revision': 'da985ba0987f70aaeb84a80f2851cfac8c697a7b',
                'architecture': 'Trainable weighted SSL layers -> original MLP -> current ConvNeXt/eight-path AASIST'},
}
JOBS = [{'number': 2*i+j+1, 'model': model, 'seed': seed,
         'run_name': f'{model}_{"xlsr300m" if model == "aasist1" else "w2vbert_weighted"}_seed{seed}_20261121'}
        for i, model in enumerate(MODELS) for j, seed in enumerate((42, 43))]


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def status(state, **values):
    values.update(state=state, updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    atomic_json(STATE / 'status.json', values)
    print(json.dumps(values), flush=True)


def overrides(job):
    return [f"model={MODELS[job['model']]['config']}", f"train.seed={job['seed']}",
            'train.fsdp_buffer_dtype=float32', 'train.max_epochs=10',
            'train.early_stopping_patience_steps=100000', 'val.training_steps_to_eval=25000',
            'train.keep_best_only=true', 'data.train_config.train_single_csv=null',
            'data.dev_config.val_csv_dir=null', 'data.train_config.train_data_percent=100',
            'data.train_config.force_apply_codec=null', 'data.train_config.force_apply_augs=null',
            'continue_from_checkpoint=null']


def interrupted_run(job):
    from omegaconf import OmegaConf
    candidates = []
    for metadata in (ROOT / 'outputs' / job['run_name']).glob('run_*/checkpoints/best.json'):
        run = metadata.parent.parent
        cfg = OmegaConf.load(run / '.hydra/config.yaml')
        if int(cfg.train.seed) != job['seed'] or cfg.train.fsdp_buffer_dtype != 'float32':
            raise ValueError(f'Changed run protocol: {run}')
        best = json.loads(metadata.read_text())
        checkpoint = metadata.parent / best['checkpoint']
        if checkpoint.name != f"step_{int(best['step'])}.pt":
            raise ValueError('Inconsistent best checkpoint')
        for name in ['pytorch_model_fsdp.bin', 'optimizer.bin', 'scheduler.bin',
                     *[f'random_states_{rank}.pkl' for rank in range(6)]]:
            p = checkpoint / name
            if not p.is_file() or p.stat().st_size == 0:
                raise FileNotFoundError(f'Incomplete checkpoint: {p}')
        candidates.append((run, checkpoint, best))
    if len(candidates) > 1:
        raise ValueError(f'Multiple interrupted runs for {job["run_name"]}')
    return candidates[0] if candidates else None


def main():
    os.chdir(ROOT)
    STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if Path(os.environ.get('CONDA_PREFIX', '')).name != 'antispoof3':
        raise RuntimeError('Activate antispoof3')
    source = STATE / 'source.env'
    if not source.exists():
        raise FileNotFoundError(source)
    result = subprocess.run(['bash', '-c', 'set -a; source "$1"; env -0', 'bash', str(source)],
                            capture_output=True, check=True)
    os.environ.update(dict(item.decode().split('=', 1) for item in result.stdout.split(b'\0') if item))
    atomic_json(STATE / 'experiments.json', JOBS)
    if not (STATE / 'protocol.json').exists():
        paths = ['configs/model/aasist1_xlsr300m.yaml', 'configs/model/aasist4_w2vbert_weighted.yaml',
                 'configs/model/w2v_bert2_weighted_2mlp_mlp_plus_aasist.yaml', 'models/aasist_classic.py',
                 'models/kan_aasist/model.py', 'models/kan_aasist/encoder.py',
                 'models/ssl_encoders/w2v_bert_2.py', 'train/train.py', 'train/trainer.py',
                 'utils/fsdp_precision.py', 'configs/data/data.yaml', 'configs/augmentations/augmentations.yaml',
                 'configs/accelerate_config.yaml', 'scripts/run_aasist_seed_repeats.py']
        atomic_json(STATE / 'protocol.json', {
            'models': MODELS, 'jobs': JOBS, 'seeds': [42, 43],
            'initialization': 'Fresh pretrained SSL for every run; randomly initialized head; no previous fine-tuned checkpoints',
            'training': 'Full SSL and full downstream head; no LoRA or partial freezing',
            'data': 'Full default train/validation, 52 training sources and 9 validation sources; dataset-level augmentation flags unchanged',
            'max_epochs': 10, 'validation_interval_steps': 25000,
            'early_stopping_patience_steps': 100000, 'batch_size_per_gpu': 32,
            'gradient_accumulation_steps': 1, 'world_size': 6, 'effective_batch_size': 192,
            'lr': 1e-5, 'mixed_precision_parameters': 'bfloat16', 'mixed_precision_buffers': 'float32',
            'batchnorm_compute_dtype': 'float32 (including functional affine casts for cuDNN backward)',
            'sampler': 'Accelerate SeedableRandomSampler, data_seed equals run seed',
            'checkpoint_retention': 'One best-by-validation-EER checkpoint per run, isolated across all four runs',
            'evaluation_note': 'Future evaluation must retain FP32 buffers; historical BF16 scores are a different numerical protocol',
            'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths},
        })
    from huggingface_hub import snapshot_download
    for index, job in enumerate(JOBS):
        complete = STATE / f"{job['number']:02d}.completed.json"
        if complete.exists():
            if json.loads(complete.read_text())['job'] != job:
                raise ValueError(f'Changed job: {complete}')
            continue
        definition = MODELS[job['model']]
        snapshot = Path(snapshot_download(definition['model_id'], revision=definition['revision'],
            cache_dir=str(Path(definition['cache']) / 'hub'), local_files_only=True,
            allow_patterns=['config.json', 'preprocessor_config.json', 'pytorch_model.bin', 'model.safetensors']))
        if not any((snapshot / n).is_file() for n in ('pytorch_model.bin', 'model.safetensors')):
            raise FileNotFoundError(f'Pretrained weights missing: {snapshot}')
        ref = snapshot.parent.parent / 'refs/main'
        ref.parent.mkdir(exist_ok=True); ref.write_text(definition['revision'])
        updates = {'PROJECT_ROOT': ROOT, 'CONFIG_PATH': ROOT / 'configs',
                   'TRAIN_SCRIPT_PATH': ROOT / 'train/train.py',
                   'ACCELERATE_CONFIG_PATH': ROOT / 'configs/accelerate_config.yaml',
                   'WANDB_RUN_NAME': job['run_name'], 'MLOP_RUN': job['run_name'],
                   'MAX_EPOCHS': 10, 'TRAIN_STEPS_TO_EVAL': 25000,
                   'EARLY_STOPPING_PATIENCE_STEPS': 100000, 'TRAIN_SEED': job['seed'],
                   'PYTHONHASHSEED': job['seed'], 'TRAIN_BATCH_SIZE': 32, 'VAL_BATCH_SIZE': 32,
                   'GRADIENT_ACCUMULATION_STEPS': 1, 'EVAL_AFTER_EPOCH': 'false', 'EVAL_FIRST': 'false',
                   'TRAIN_SINGLE_CSV': '', 'VAL_CSV_DIR': '', 'HF_HOME': definition['cache'],
                   'HF_HUB_CACHE': Path(definition['cache']) / 'hub',
                   'HUGGINGFACE_HUB_CACHE': Path(definition['cache']) / 'hub',
                   'TRANSFORMERS_CACHE': Path(definition['cache']) / 'hub',
                   'HF_HUB_OFFLINE': 1, 'TRANSFORMERS_OFFLINE': 1}
        envfile = STATE / f"{job['number']:02d}.env"
        write_env(source, envfile, updates)
        write_env(ROOT / '.env', ROOT / '.env', {k: updates[k] for k in
            ('WANDB_RUN_NAME', 'MLOP_RUN', 'MAX_EPOCHS', 'TRAIN_STEPS_TO_EVAL', 'EARLY_STOPPING_PATIENCE_STEPS')})
        env = os.environ.copy(); env.update({k: str(v) for k, v in updates.items()})
        env['ENV_FILE_PATH'] = str(envfile)
        started = time.time(); resume = interrupted_run(job)
        command = overrides(job)
        if resume:
            output, checkpoint, best = resume
            command = [x for x in command if not x.startswith('continue_from_checkpoint=')]
            command.append(f'continue_from_checkpoint={checkpoint}')
        else:
            output = ROOT / 'outputs' / job['run_name'] / time.strftime('run_%Y-%m-%d_%H-%M-%S', time.gmtime())
            if output.exists():
                raise FileExistsError(output)
        logfile = STATE / f"{job['number']:02d}.log"
        values = {'experiment': job['number'], 'model': job['model'], 'seed': job['seed'],
                  'run_name': job['run_name'], 'queue_position': index + 1, 'queue_length': len(JOBS),
                  'output_directory': str(output), 'log': str(logfile), 'attempt_started_at': started}
        if resume:
            values.update(resumed_from_checkpoint=str(checkpoint), resume_step=best['step'])
        status('starting', **values)
        with logfile.open('a') as log:
            process = subprocess.Popen(['./train/train.sh', *command, f'hydra.run.dir={output}'],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                for filename, key in [('checkpoints/best.json', 'best'), ('initialization.json', 'initialization'),
                                      ('fsdp_precision.json', 'precision')]:
                    path = output / filename
                    if path.exists():
                        values[key] = json.loads(path.read_text())
                status('running', pid=process.pid, **values)
                time.sleep(30)
            if process.returncode:
                raise RuntimeError(f'{job["run_name"]} exited {process.returncode}; see {logfile}')
        values['best'] = json.loads((output / 'checkpoints/best.json').read_text())
        atomic_json(complete, {'job': job, 'started_at': started, 'completed_at': time.time(), **values})
    status('complete', experiments=len(JOBS), saved_best_checkpoints=len(JOBS))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if STATE.exists():
            status('failed', error=str(exc))
        raise
