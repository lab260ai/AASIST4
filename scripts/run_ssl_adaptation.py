#!/usr/bin/env python3
"""Train five SSL adaptation policies for XLS-R 300M and W2V-BERT 2.0."""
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

STATE = ROOT / 'finetuning-experiments/runs/sequence_20261107'
MODES = ('lora', 'last_half', 'first_half', 'last_layer', 'frozen')
ENCODERS = {
    'xlsr300m': {'config': 'xlsr300m_ssl_adaptation', 'model_id': 'facebook/wav2vec2-xls-r-300m',
                 'cache': '/data/home/maslov/.cache/huggingface'},
    'w2vbert600m': {'config': 'w2v_bert2_ssl_adaptation', 'model_id': 'facebook/w2v-bert-2.0',
                   'cache': str(ROOT / 'local/checkpoints/huggingface_ssl_adaptation')},
}
JOBS = [{'number': i * len(MODES) + j + 1, 'encoder': encoder, 'mode': mode,
         'run_name': f'ssl_adaptation_{encoder}_{j+1:02d}_{mode}'}
        for i, encoder in enumerate(ENCODERS) for j, mode in enumerate(MODES)]


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n'); tmp.replace(path)


def status(state, **values):
    values.update(state=state, updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    atomic_json(STATE / 'status.json', values); print(json.dumps(values), flush=True)


def overrides(job):
    return [f"model={ENCODERS[job['encoder']]['config']}",
            f"model.config.ssl_training.mode={job['mode']}",
            'data.train_config.train_single_csv=null', 'data.dev_config.val_csv_dir=null',
            'data.train_config.train_data_percent=100', 'data.train_config.force_apply_codec=null',
            'data.train_config.force_apply_augs=null', 'train.max_epochs=10',
            'val.training_steps_to_eval=25000', 'train.early_stopping_patience_steps=50000',
            'train.keep_best_only=true', 'continue_from_checkpoint=null']


def interrupted_checkpoint(job, previous):
    """Reuse the last run after a reboot; require its complete best state."""
    if previous.get('run_name') != job['run_name']:
        return None
    if previous.get('experiment') != job['number']:
        raise ValueError('Interrupted experiment number does not match the queue')
    output = Path(previous['output_directory']).resolve()
    expected_parent = (ROOT / 'outputs' / job['run_name']).resolve()
    if output.parent != expected_parent:
        raise ValueError(f'Interrupted output is outside this experiment: {output}')
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(output / '.hydra/config.yaml')
    if (cfg.model.config.ssl_training.mode != job['mode'] or
        cfg.model.config.ssl_encoder.params.model_name_or_path != ENCODERS[job['encoder']]['model_id']):
        raise ValueError('Interrupted model configuration differs from the queue')
    if cfg.train.get('fsdp_buffer_dtype') is not None:
        raise ValueError('This historical queue expects its original buffer precision')
    best = json.loads((output / 'checkpoints/best.json').read_text())
    checkpoint = output / 'checkpoints' / f"step_{int(best['step'])}.pt"
    if best['checkpoint'] != checkpoint.name:
        raise ValueError('Best checkpoint name and step disagree')
    required = ['pytorch_model_fsdp.bin', 'optimizer.bin', 'scheduler.bin',
                *[f'random_states_{rank}.pkl' for rank in range(6)]]
    for name in required:
        path = checkpoint / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f'Incomplete resume state: {path}')
    return output, checkpoint, best


def main():
    os.chdir(ROOT); STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / '.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if Path(os.environ.get('CONDA_PREFIX', '')).name != 'antispoof3':raise RuntimeError('Activate antispoof3')
    result = subprocess.run(['bash', '-c', 'set -a; source "$1"; env -0', 'bash', str(STATE / 'source.env')],
                            capture_output=True, check=True)
    os.environ.update(dict(item.decode().split('=', 1) for item in result.stdout.split(b'\0') if item))
    previous = json.loads((STATE / 'status.json').read_text()) if (STATE / 'status.json').exists() else {}
    atomic_json(STATE / 'experiments.json', JOBS)
    protocol = {
        'models': ENCODERS, 'policies': list(MODES), 'head': 'MLP/AASIST fully trainable in every run',
        'dataset_protocol': 'All default train/val/test; original dataset-level augmentation settings',
        'training_sources': 52, 'validation_sources': 9, 'test_and_reference_csvs': 26,
        'max_epochs': 10, 'validation_interval': 25000, 'early_stopping_patience_steps': 50000,
        'train_batch_size_per_gpu': 32, 'validation_batch_size_per_gpu': 32,
        'gradient_accumulation_steps': 1, 'lr': 1e-5,
        'layer_definition': '24 encoder blocks: first_half=0..11, last_half=12..23, last_layer=23; other SSL parameters frozen',
        'frozen_module_mode': 'eval (including BatchNorm buffers); selected blocks or LoRA dropout train; head train',
        'lora': {'rank': 16, 'alpha': 32, 'dropout': .05, 'projections': 'query and value in each encoder block',
                 'implementation': 'models/ssl_training.py, native linear low-rank updates',
                 'reference': 'https://arxiv.org/abs/2106.09685'},
        'automatic_test_evaluation': 'After all training, best checkpoints on all 26 CSVs, including single-class scores',
        'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
            ('models/ssl_training.py', 'models/wrappers.py', 'models/registry/registry.py',
             'train/train.py', 'train/trainer.py', 'scripts/run_ssl_adaptation.py')},
    }
    # Preserve the original source fingerprints when resuming an existing series.
    if not (STATE / 'protocol.json').exists():
        atomic_json(STATE / 'protocol.json', protocol)
    from huggingface_hub import snapshot_download
    for index, job in enumerate(JOBS):
        complete = STATE / f"{job['number']:02d}.completed.json"
        if complete.exists():
            if json.loads(complete.read_text())['job'] != job:raise ValueError(f'Changed job: {complete}')
            continue
        definition = ENCODERS[job['encoder']]
        if job['encoder'] == 'w2vbert600m' and not (STATE / 'bert_cache.json').exists():
            # Initial prefetch normally finishes during the XLS-R jobs. This
            # fallback also makes the queue recoverable after a server restart.
            os.environ['HF_HUB_OFFLINE'] = '0'
            from huggingface_hub import HfApi
            status('downloading_model', model_id=definition['model_id'])
            info = HfApi().model_info(definition['model_id'])
            files = {item.rfilename for item in info.siblings}
            weight = 'model.safetensors' if 'model.safetensors' in files else 'pytorch_model.bin'
            snapshot = snapshot_download(definition['model_id'], revision=info.sha,
                cache_dir=str(Path(definition['cache']) / 'hub'),
                allow_patterns=['config.json', 'preprocessor_config.json', weight], local_files_only=False)
            atomic_json(STATE / 'bert_cache.json', {'model_id': definition['model_id'], 'revision': info.sha,
                                                  'snapshot': snapshot, 'weight_file': weight})
        revision = None
        if job['encoder'] == 'w2vbert600m':
            revision = json.loads((STATE / 'bert_cache.json').read_text())['revision']
            reference = Path(definition['cache']) / 'hub/models--facebook--w2v-bert-2.0/refs/main'
            reference.parent.mkdir(parents=True, exist_ok=True); reference.write_text(revision)
        snapshot = snapshot_download(definition['model_id'], revision=revision, cache_dir=str(Path(definition['cache']) / 'hub'),
            allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors', 'pytorch_model.bin'],
            local_files_only=True)
        info = json.loads((Path(snapshot) / 'config.json').read_text())
        if info['num_hidden_layers'] != 24:raise ValueError('Expected a 24-block encoder')
        updates = {'PROJECT_ROOT': ROOT, 'CONFIG_PATH': ROOT / 'configs', 'TRAIN_SCRIPT_PATH': ROOT / 'train/train.py',
                   'WANDB_RUN_NAME': job['run_name'], 'MLOP_RUN': job['run_name'], 'MAX_EPOCHS': 10,
                   'TRAIN_STEPS_TO_EVAL': 25000, 'EARLY_STOPPING_PATIENCE_STEPS': 50000,
                   'TRAIN_BATCH_SIZE': 32, 'VAL_BATCH_SIZE': 32, 'GRADIENT_ACCUMULATION_STEPS': 1,
                   'EVAL_AFTER_EPOCH': 'false', 'EVAL_FIRST': 'false', 'TRAIN_SINGLE_CSV': '', 'VAL_CSV_DIR': '',
                   'HF_HOME': definition['cache'], 'HF_HUB_CACHE': Path(definition['cache']) / 'hub',
                   'HUGGINGFACE_HUB_CACHE': Path(definition['cache']) / 'hub', 'TRANSFORMERS_CACHE': Path(definition['cache']) / 'hub',
                   'HF_HUB_OFFLINE': 1, 'TRANSFORMERS_OFFLINE': 1}
        envfile = STATE / f"{job['number']:02d}.env"; write_env(STATE / 'source.env', envfile, updates)
        write_env(ROOT / '.env', ROOT / '.env', {k: updates[k] for k in
            ('WANDB_RUN_NAME', 'MLOP_RUN', 'MAX_EPOCHS', 'TRAIN_STEPS_TO_EVAL', 'EARLY_STOPPING_PATIENCE_STEPS')})
        env = os.environ.copy(); env['ENV_FILE_PATH'] = str(envfile)
        started = time.time(); logfile = STATE / f"{job['number']:02d}.log"
        resume = interrupted_checkpoint(job, previous)
        command_overrides = overrides(job)
        if resume:
            output, checkpoint, best = resume
            command_overrides = [item for item in command_overrides if not item.startswith('continue_from_checkpoint=')]
            command_overrides.append(f'continue_from_checkpoint={checkpoint}')
            atomic_json(STATE / f"{job['number']:02d}.resume_{int(started)}.json", {
                'previous_status': previous, 'attempt_started_at': started,
                'checkpoint': str(checkpoint), 'resume_step': best['step'],
                'source_sha256': protocol['source_sha256'],
            })
        else:
            output = ROOT / 'outputs' / job['run_name'] / time.strftime('run_%Y-%m-%d_%H-%M-%S', time.gmtime())
            if output.exists():raise FileExistsError(f'Output directory already exists: {output}')
        values = {'experiment': job['number'], 'encoder': job['encoder'], 'mode': job['mode'],
                  'run_name': job['run_name'], 'queue_position': index + 1, 'queue_length': len(JOBS),
                  'model_revision': Path(snapshot).name, 'log': str(logfile), 'output_directory': str(output)}
        if resume:
            values.update(resumed_from_checkpoint=str(checkpoint), resume_step=best['step'], best=best)
        with logfile.open('a') as log:
            process = subprocess.Popen(['./train/train.sh', *command_overrides, f'hydra.run.dir={output}'], cwd=ROOT, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                if output.exists():
                    for name, key in [('checkpoints/best.json', 'best'), ('trainability.json', 'trainability')]:
                        p = output / name
                        if p.exists():
                            item = json.loads(p.read_text())
                            values[key] = {k: v for k, v in item.items() if k not in ('trainable_parameter_names', 'lora_projections')}
                status('running', pid=process.pid, **values); time.sleep(30)
            if process.returncode:raise RuntimeError(f"{job['run_name']} exited {process.returncode}; see {logfile}")
        atomic_json(complete, {'job': job, 'started_at': started, 'completed_at': time.time(), **values})
    status('evaluating_best_checkpoints', training_experiments=len(JOBS))
    with (STATE / 'test_queue.log').open('a') as log:
        result = subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/run_ssl_adaptation_evaluation.py')],
                                cwd=ROOT, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Test evaluation failed; see test_queue.log')
    status('complete', experiments=len(JOBS), evaluated_models=len(JOBS))


if __name__ == '__main__':
    try:main()
    except BaseException as exc:
        if STATE.exists():status('failed', error=str(exc))
        raise
