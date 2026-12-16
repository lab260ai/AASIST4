#!/usr/bin/env python3
"""Sequential XLS-R 1B/2B evaluation, retaining scores for every CSV."""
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
from omegaconf import OmegaConf
import pandas as pd
from scripts import run_augmentation_evaluation as shared
from scripts.run_augmentation_experiments import write_env

STATE = ROOT / 'model-experiments/test_evaluation_20261024'


def evaluation_entrypoint(job):
    """Allow opt-in evaluator adapters while preserving existing callers."""
    path = ROOT / job.get('evaluation_entrypoint', 'evaluation/single_class_evaluation.py')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def status(**values):
    values['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    shared.atomic_json(STATE / 'status.json', values)
    print(json.dumps(values), flush=True)


def selected_checkpoints():
    jobs = []
    for number, size in enumerate(('1b', '2b'), 1):
        name = f'w2v2x{size}_2mlp_mlp_aasist_original_data' + ('_5epochs' if size == '2b' else '')
        candidates = list((ROOT / 'outputs' / name).glob('*/checkpoints/best.json'))
        if not candidates:
            raise FileNotFoundError(f'No best checkpoint for {name}')
        metadata = min(candidates, key=lambda p: float(json.loads(p.read_text())['overall_eer']))
        best = json.loads(metadata.read_text())
        checkpoint = metadata.parent / best['checkpoint']
        weights = checkpoint / 'pytorch_model_fsdp.bin'
        config_path = checkpoint.parent.parent / '.hydra/config.yaml'
        config = OmegaConf.load(config_path)
        model_id = f'facebook/wav2vec2-xls-r-{size}'
        if config.model.config.ssl_encoder.params.model_name_or_path != model_id:
            raise ValueError(f'Unexpected model in {config_path}')
        if not weights.is_file():
            raise FileNotFoundError(weights)
        jobs.append({'experiment': number, 'profile': f'xlsr_{size}', 'run_name': name,
                     'checkpoint': str(checkpoint), 'best_step': best['step'],
                     'validation_eer_percent': best['overall_eer'], 'model_id': model_id,
                     'model_config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
                     'weights_size': weights.stat().st_size, 'weights_mtime_ns': weights.stat().st_mtime_ns})
    return jobs


def manifest():
    shared.STATE = STATE
    evaluation, datasets, _ = shared.manifest()
    protocol = json.loads((STATE / 'test_manifest.json').read_text())
    protocol.pop('sha256')
    for source in ('scripts/run_xlsr_evaluation.py', 'evaluation/single_class_evaluation.py',
                   'utils/__init__.py', 'models/ssl_encoders/w2v2.py'):
        protocol['source_sha256'][source] = hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
    protocol['single_class_policy'] = 'Save every audio score; undefined metrics are null'
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    shared.atomic_json(STATE / 'test_manifest.json', {**protocol, 'sha256': digest})
    return evaluation, datasets, digest


def update_tables(jobs, datasets):
    rows, matrix = [], []
    for job in jobs:
        path = STATE / f"{job['experiment']:02d}/results.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        row = {'experiment': job['experiment'], 'model': job['profile']}
        for metric in result['metrics']:
            rows.append({'experiment': job['experiment'], 'model': job['profile'], **metric})
            row[metric['subset']] = metric['eer_percent'] if metric['status'] == 'ok' else 'N/A'
        matrix.append(row)
    if rows:
        shared.write_csv(STATE / 'metrics.csv', rows,
                         ['experiment', 'model', 'subset', 'partition', 'samples', 'bonafide', 'spoof',
                          'status', 'eer_percent', 'min_dcf', 'cllr', 'score_csv', 'reason'])
        shared.write_csv(STATE / 'eer_matrix.csv', matrix,
                         ['experiment', 'model'] + [d['subset'] for d in datasets])
    report = ['# Тестирование XLS-R 1B и 2B', '',
              'Лучшие validation-checkpoints; исходный `evaluation/eval.sh` и аудиопротокол: '
              'mono, 16 kHz, preemphasis, случайный crop/pad до 64600 отсчётов. '
              'TTA и window slicing отключены. Скоры — исходные logits двух классов.', '',
              'Все одноклассовые CSV оцениваются полностью. Их скоры сохраняются; '
              'EER/minDCF/CLLR отмечены N/A (null в JSON). `—` означает, что набор ещё не завершён.', '']
    for partition, title in [('test', 'Тестовые наборы'), ('reference_dev', 'Дополнительные dev-наборы')]:
        names = [d['subset'] for d in datasets if d['partition'] == partition]
        report += [f'## {title}', '', '| Модель | ' + ' | '.join(names) + ' |',
                   '|---|' + '|'.join(['---:'] * len(names)) + '|']
        for job in jobs:
            row = next((r for r in matrix if r['experiment'] == job['experiment']), {})
            vals = [f"{row[name]:.4f}" if isinstance(row.get(name), (float, int))
                    else str(row.get(name, '—')) for name in names]
            report.append(f"| {job['profile']} | " + ' | '.join(vals) + ' |')
        report.append('')
    report += ['CSV каждого набора: `01/scores/<subset>.csv` для 1B и `02/scores/<subset>.csv` для 2B. '
               'Колонки: `audio_path, score_spoof, score_bonafide, label`. '
               'Проверяются количество строк, порядок путей, метки и конечность скоров. '
               'Исходный загрузчик заменяет нечитаемое аудио тишиной и пишет ошибку в evaluation.log.', '',
               'MLOP работает в штатном noop-режиме; результаты сохраняются локально. '
               'Конфиги, manifest, checkpoint fingerprints и JSON-результаты лежат рядом.', '']
    temp = STATE / 'results.md.tmp'
    temp.write_text('\n'.join(report)); temp.replace(STATE / 'results.md')


def main():
    os.chdir(ROOT); STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / '.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if Path(os.environ.get('CONDA_PREFIX', '')).name != 'antispoof3':
        raise RuntimeError('Activate conda antispoof3')
    # Read a private launch environment, without printing credentials.
    result = subprocess.run(['bash', '-c', 'set -a; source "$1"; env -0',
                             'bash', str(STATE / 'launch.env')], capture_output=True, check=True)
    os.environ.update(dict(item.decode().split('=', 1) for item in result.stdout.split(b'\0') if item))
    jobs = selected_checkpoints()
    shared.atomic_json(STATE / 'experiments.json', jobs)
    status(state='preparing')
    evaluation, datasets, digest = manifest()
    process = None
    try:
        for job in jobs:
            output = STATE / f"{job['experiment']:02d}"; output.mkdir(exist_ok=True)
            signature = {**job, 'manifest_sha256': digest}
            complete = output / 'completed.json'
            saved_path = output / 'results.json'
            metrics = {}
            if saved_path.exists():
                saved = json.loads(saved_path.read_text())
                if saved['signature'] != signature:
                    raise RuntimeError(f'{saved_path}: inputs changed; use a new output directory')
                for metric in saved['metrics']:
                    dataset = next(d for d in datasets if d['subset'] == metric['subset'])
                    metrics[metric['subset']] = shared.score_metrics(Path(metric['score_csv']), dataset)
            # A private checkpoint view keeps these scores separate from old evaluations.
            checkpoint = Path(job['checkpoint'])
            view = output / 'checkpoints' / checkpoint.name; view.mkdir(parents=True, exist_ok=True)
            for file in checkpoint.iterdir():
                if file.name.startswith(('pytorch_model_', 'random_states_')):
                    link = view / file.name
                    if not link.exists():link.symlink_to(file)
            score_dir = output / 'evaluation' / checkpoint.name; score_dir.mkdir(parents=True, exist_ok=True)
            if not (output / 'scores').exists():(output / 'scores').symlink_to(score_dir, target_is_directory=True)
            def persist():
                shared.atomic_json(saved_path, {'signature': signature,
                    'metrics': [metrics[d['subset']] for d in datasets if d['subset'] in metrics]})
                update_tables(jobs, datasets)
            persist()
            remaining = sorted([d for d in datasets if d['subset'] not in metrics],
                               key=lambda d: d['status'] != 'single_class')
            if remaining:
                config = OmegaConf.load(checkpoint.parent.parent / '.hydra/config.yaml')
                config.evaluation = OmegaConf.create(evaluation)
                if job.get('evaluation_batch_size') is not None:
                    config.evaluation.batch_size = int(job['evaluation_batch_size'])
                if job.get('evaluation_seed') is not None:
                    config.evaluation.seed = int(job['evaluation_seed'])
                config.evaluation.data.datasets = {d['subset']: {'annot_path': d['annot_path']} for d in remaining}
                config.hydra = {'run': {'dir': str(output / 'hydra_${now:%Y-%m-%d_%H-%M-%S}')}, 'job': {'chdir': False}}
                config_dir = output / 'configs'; config_dir.mkdir(exist_ok=True)
                OmegaConf.save(config, config_dir / 'config.yaml')
                launcher = output / 'launcher'; (launcher / 'evaluation').mkdir(parents=True, exist_ok=True)
                for link, target in [(launcher / 'configs', ROOT / 'configs'),
                                     (launcher / 'evaluation/evaluation.py', evaluation_entrypoint(job))]:
                    if not link.exists():link.symlink_to(target, target_is_directory=target.is_dir())
                cache = Path(job.get('hf_cache', ROOT / f"local/checkpoints/huggingface_xlsr{job['profile'][-2:]}"))
                name = job['run_name'] + '_test_all_subsets'
                write_env(STATE / 'launch.env', output / '.env', {
                    'PROJECT_ROOT': launcher, 'CONFIG_PATH': config_dir, 'MODEL_PATH': view,
                    'HF_HOME': cache, 'HF_HUB_CACHE': cache / 'hub', 'HUGGINGFACE_HUB_CACHE': cache / 'hub',
                    'TRANSFORMERS_CACHE': cache / 'hub', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                    'PYTHONPATH': os.pathsep.join(filter(None, [str(ROOT / 'augmentation-experiments/test_evaluation/vendor'),
                                                             os.environ.get('PYTHONPATH', '')])),
                    'MLOP_RUN': name, 'WANDB_RUN_NAME': name, 'USE_TORCH_COMPILE': '1' if config.train.get('compile_model', False) else '',
                    'PYTHONUNBUFFERED': '1',
                })
                write_env(ROOT / '.env', ROOT / '.env', {'MLOP_RUN': name, 'WANDB_RUN_NAME': name})
                with (output / 'evaluation.log').open('a') as log:
                    process = subprocess.Popen(['bash', str(ROOT / 'evaluation/eval.sh')], cwd=output,
                                               stdout=log, stderr=subprocess.STDOUT)
                    while True:
                        for dataset in remaining:
                            path = score_dir / (dataset['subset'] + '.csv')
                            if dataset['subset'] in metrics or not path.is_file():continue
                            try:metric = shared.score_metrics(path, dataset)
                            except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):continue
                            metrics[dataset['subset']] = metric
                            print(json.dumps({'model': job['profile'], **metric}), flush=True)
                            persist()
                        code = process.poll()
                        status(state='running' if code is None else 'finishing', **job,
                               completed_subsets=len(metrics), total_subsets=len(datasets),
                               single_class_scored=sum(m['status'] == 'single_class' for m in metrics.values()),
                               evaluation_log=str(output / 'evaluation.log'))
                        if code is not None:
                            process = None
                            if code:raise RuntimeError(f"Evaluation {job['profile']} exited {code}; see {output / 'evaluation.log'}")
                            break
                        time.sleep(15)
                for dataset in remaining:
                    if dataset['subset'] not in metrics:
                        metrics[dataset['subset']] = shared.score_metrics(score_dir / (dataset['subset'] + '.csv'), dataset)
            persist(); shared.atomic_json(complete, signature)
        status(state='complete', experiments=len(jobs), datasets=len(datasets),
               single_class_subsets=sum(d['status'] == 'single_class' for d in datasets))
    except BaseException as exc:
        if process is not None:
            process.terminate(); process.wait()
        status(state='failed', error=str(exc))
        raise


if __name__ == '__main__':
    main()
