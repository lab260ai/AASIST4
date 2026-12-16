#!/usr/bin/env python3
"""Evaluate the five augmentation checkpoints through the unchanged evaluation/eval.sh."""
import csv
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
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scripts.run_augmentation_experiments import JOBS, STATE as TRAIN_STATE, write_env
from utils.evaluation_utils import calculate_minDCF_EER_CLLR
from utils.formating import format_label

STATE = ROOT / 'augmentation-experiments/test_evaluation'


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def source_environment():
    result = subprocess.run(['bash', '-c', 'set -a; source "$1"; env -0',
                             'bash', str(ROOT / '.env')], capture_output=True, check=True)
    environment = dict(item.decode().split('=', 1) for item in result.stdout.split(b'\0') if item)
    os.environ.update(environment)


def selected_checkpoints():
    result = []
    for profile in JOBS:
        number = profile['number']
        completed = json.loads((TRAIN_STATE / f'{number:02d}.completed.json').read_text())
        candidates = list((ROOT / 'outputs' / completed['run_name']).glob('*/checkpoints/best.json'))
        if len(candidates) != 1:
            raise ValueError(f"{completed['run_name']}: expected exactly one best checkpoint")
        best = json.loads(candidates[0].read_text())
        checkpoint = candidates[0].parent / best['checkpoint']
        weights = checkpoint / 'pytorch_model_fsdp.bin'
        if not weights.is_file():
            raise FileNotFoundError(weights)
        cfg_path = checkpoint.parent.parent / '.hydra/config.yaml'
        cfg = OmegaConf.load(cfg_path)
        if bool(cfg.model.config.get('feature_augmentation')) != (number == 5):
            raise ValueError(f'Unexpected feature augmentation config for experiment {number}')
        result.append({'experiment': number, 'profile': profile['name'],
                       'run_name': completed['run_name'], 'checkpoint': str(checkpoint),
                       'best_step': best['step'], 'validation_eer_percent': best['overall_eer'],
                       'model_config_sha256': hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
                       'weights_size': weights.stat().st_size,
                       'weights_mtime_ns': weights.stat().st_mtime_ns})
    return result


def manifest():
    OmegaConf.register_new_resolver('hydra', lambda key: str(ROOT), replace=True)
    cfg = OmegaConf.create({'paths': OmegaConf.load(ROOT / 'configs/paths/def_paths.yaml'),
                            'evaluation': OmegaConf.load(ROOT / 'configs/evaluation/evaluation.yaml')})
    del cfg.evaluation['defaults']
    cfg.evaluation.data = OmegaConf.load(ROOT / 'configs/evaluation/data/data.yaml')
    evaluation = OmegaConf.to_container(cfg.evaluation, resolve=True)
    datasets = []
    for name, settings in evaluation['data']['datasets'].items():
        path = Path(settings['annot_path']).resolve()
        frame = pd.read_csv(path, usecols=['audio_path', 'label'])
        labels = frame.label.map(format_label)
        if labels.isna().any() or not labels.isin([0, 1]).all() or frame.audio_path.isna().any():
            raise ValueError(f'{name}: invalid paths or labels')
        if frame.empty:
            raise ValueError(f'{name}: empty evaluation dataset')
        counts = labels.value_counts()
        dataset = {'subset': name, 'annot_path': str(path), 'samples': len(frame),
                   'bonafide': int(counts.get(1, 0)), 'spoof': int(counts.get(0, 0)),
                   'partition': 'reference_dev' if '/metadata_dev/' in str(path) else 'test',
                   'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                   'status': 'single_class' if labels.nunique() < 2 else 'pending'}
        datasets.append(dataset)
        print(json.dumps(dataset), flush=True)
    sources = ['evaluation/eval.sh', 'evaluation/evaluation.py', 'evaluation/dataset.py',
               'utils/audio_utils.py', 'utils/evaluation_utils.py', 'utils/metrics.py',
               'configs/accelerate_config.yaml', 'scripts/run_augmentation_evaluation.py',
               'evaluation/augmentation_evaluation.py']
    protocol = {'evaluation_config': evaluation, 'datasets': datasets,
                'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                  for name in sources}}
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    atomic_json(STATE / 'test_manifest.json', {**protocol, 'sha256': digest})
    return evaluation, datasets, digest


def single_class_metric(dataset):
    return {key: dataset[key] for key in ('subset', 'samples', 'bonafide', 'spoof', 'partition')} | {
        'status': 'single_class', 'eer_percent': None, 'min_dcf': None, 'cllr': None,
        'reason': 'EER requires both bonafide and spoof samples'}


def score_metrics(path, dataset):
    """Reject partial or misaligned score CSVs before accepting an EER."""
    frame = pd.read_csv(path)
    source = pd.read_csv(dataset['annot_path'], usecols=['audio_path', 'label'])
    if len(frame) != len(source):
        raise ValueError(f"{dataset['subset']}: scored {len(frame)}/{len(source)} samples")
    if frame.audio_path.tolist() != source.audio_path.tolist():
        raise ValueError(f"{dataset['subset']}: score paths do not match input order")
    expected = source.label.map(format_label).to_numpy()
    if not np.array_equal(frame.label.to_numpy(), expected):
        raise ValueError(f"{dataset['subset']}: score labels do not match input labels")
    if not np.isfinite(frame[['score_bonafide', 'score_spoof']].to_numpy()).all():
        raise ValueError(f"{dataset['subset']}: non-finite scores")
    if np.unique(expected).size < 2:
        return single_class_metric(dataset) | {'score_csv': str(path)}
    dcf, eer, cllr = calculate_minDCF_EER_CLLR(frame.score_bonafide.tolist(), expected.tolist())
    return {key: dataset[key] for key in ('subset', 'samples', 'bonafide', 'spoof', 'partition')} | {
        'status': 'ok', 'eer_percent': float(eer), 'min_dcf': float(dcf),
        'cllr': float(cllr), 'score_csv': str(path)}


def write_csv(path, rows, fields):
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def update_tables(jobs, datasets):
    rows, matrix = [], []
    for job in jobs:
        path = STATE / f"{job['experiment']:02d}/results.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        row = {'experiment': job['experiment'], 'profile': job['profile'], 'run_name': job['run_name']}
        for metric in result['metrics']:
            rows.append({'experiment': job['experiment'], 'profile': job['profile'], **metric})
            row[metric['subset']] = metric['eer_percent'] if metric['status'] == 'ok' else 'N/A'
        matrix.append(row)
    if rows:
        fields = ['experiment', 'profile', 'subset', 'partition', 'samples', 'bonafide', 'spoof',
                  'status', 'eer_percent', 'min_dcf', 'cllr', 'score_csv', 'reason']
        write_csv(STATE / 'metrics.csv', rows, fields)
        write_csv(STATE / 'eer_matrix.csv', matrix,
                  ['experiment', 'profile', 'run_name'] + [d['subset'] for d in datasets])
    report = ['# Тестовая оценка пяти экспериментов с аугментациями', '',
              'Оценка лучших весов через исходный `evaluation/eval.sh`. EER в процентах, меньше — лучше. '
              '`—` означает, что набор ещё не оценён; `N/A` — EER не определён для одного класса.', '',
              'Аудио: исходные `EvalDataset`, `load_audio`, mono, resample 16 kHz, preemphasis, '
              '`pad_random` до 64 600 отсчётов; window slicing и TTA выключены. '
              'Случайный crop сохраняет поведение исходного скрипта.', '']
    for partition, title in [('test', 'Тестовые наборы'), ('reference_dev', 'Дополнительные dev-наборы')]:
        names = [d['subset'] for d in datasets if d['partition'] == partition]
        report += [f'## {title}', '', '| Эксперимент | ' + ' | '.join(names) + ' |',
                   '|---|' + '|'.join(['---:'] * len(names)) + '|']
        for job in jobs:
            row = next((r for r in matrix if r['experiment'] == job['experiment']), {})
            vals = [f"{row[name]:.4f}" if isinstance(row.get(name), (float, int))
                    else str(row.get(name, '—')) for name in names]
            report.append(f"| {job['experiment']:02d} — {job['profile']} | " + ' | '.join(vals) + ' |')
        report.append('')
    report += ['Одноклассовые наборы не запускаются в исходном evaluator: он не поддерживает '
               'вычисление EER без обоих классов. Чужие аудио для дополнения этих наборов не добавляются.', '',
               'Для принятого результата проверяется совпадение числа оценок, путей и меток с исходным CSV. '
               'Исходный загрузчик заменяет нечитаемые аудио тишиной; такие события остаются в `evaluation.log`.', '',
               'Источники: `test_manifest.json`, `experiments.json`, `01..05/results.json`; '
               'полная сводка: `metrics.csv` и `eer_matrix.csv`. MLOP работает в штатном noop-режиме; метрики сохраняются локально.', '']
    temp = STATE / 'results.md.tmp'
    temp.write_text('\n'.join(report))
    temp.replace(STATE / 'results.md')


def main():
    os.chdir(ROOT)
    STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    process = None
    def status(**values):
        values['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        atomic_json(STATE / 'status.json', values)
        print(json.dumps(values), flush=True)
    try:
        if Path(os.environ.get('CONDA_PREFIX', '')).name != 'antispoof3':
            raise RuntimeError('Activate conda antispoof3 before evaluation')
        source_environment()
        jobs = selected_checkpoints()
        atomic_json(STATE / 'experiments.json', jobs)
        status(state='preparing')
        evaluation, datasets, digest = manifest()
        for job in jobs:
            output = STATE / f"{job['experiment']:02d}"
            output.mkdir(exist_ok=True)
            signature = {**job, 'manifest_sha256': digest}
            complete = output / 'completed.json'
            if complete.exists() and json.loads(complete.read_text()) == signature:
                print(f"Skipping completed evaluation {job['experiment']:02d}", flush=True)
                continue
            saved_path = output / 'results.json'
            metrics = {d['subset']: single_class_metric(d) for d in datasets if d['status'] == 'single_class'}
            if saved_path.exists():
                saved = json.loads(saved_path.read_text())
                if saved['signature'] == signature:
                    metrics.update({m['subset']: m for m in saved['metrics']})
                elif any(m['status'] == 'ok' for m in saved['metrics']):
                    raise RuntimeError(f'{saved_path}: evaluation inputs changed; choose a new output directory')
            checkpoint = Path(job['checkpoint'])
            score_dir = checkpoint.parent.parent / 'evaluation' / checkpoint.name
            score_dir.mkdir(parents=True, exist_ok=True)
            if not (output / 'scores').exists():
                (output / 'scores').symlink_to(score_dir, target_is_directory=True)
            def persist():
                atomic_json(saved_path, {'signature': signature,
                                         'metrics': [metrics[d['subset']] for d in datasets if d['subset'] in metrics]})
                update_tables(jobs, datasets)
            persist()
            remaining = [d for d in datasets if d['subset'] not in metrics]
            if remaining:
                config = OmegaConf.load(checkpoint.parent.parent / '.hydra/config.yaml')
                config.evaluation = OmegaConf.create(evaluation)
                config.evaluation.data.datasets = {d['subset']: {'annot_path': d['annot_path']} for d in remaining}
                config.hydra = {'run': {'dir': str(output / 'hydra_${now:%Y-%m-%d_%H-%M-%S}')},
                                'job': {'chdir': False}}
                config_dir = output / 'configs'
                config_dir.mkdir(exist_ok=True)
                OmegaConf.save(config, config_dir / 'config.yaml')
                launcher = output / 'launcher'
                (launcher / 'evaluation').mkdir(parents=True, exist_ok=True)
                for link, target in [(launcher / 'configs', ROOT / 'configs'),
                                     (launcher / 'evaluation/evaluation.py', ROOT / 'evaluation/augmentation_evaluation.py')]:
                    if not link.exists():
                        link.symlink_to(target, target_is_directory=target.is_dir())
                name = job['run_name'] + '_test'
                write_env(ROOT / '.env', output / '.env', {
                    'PROJECT_ROOT': launcher, 'CONFIG_PATH': config_dir, 'MODEL_PATH': checkpoint,
                    'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                    'PYTHONPATH': os.pathsep.join(filter(None, [str(STATE / 'vendor'), os.environ.get('PYTHONPATH', '')])),
                    'MLOP_RUN': name, 'WANDB_RUN_NAME': name,
                    'USE_TORCH_COMPILE': '1' if config.train.get('compile_model', False) else '',
                    'PYTHONUNBUFFERED': '1',
                })
                with (output / 'evaluation.log').open('a') as log:
                    process = subprocess.Popen(['bash', str(ROOT / 'evaluation/eval.sh')],
                                               cwd=output, stdout=log, stderr=subprocess.STDOUT)
                    while True:
                        for dataset in remaining:
                            name = dataset['subset']
                            score_path = score_dir / (name + '.csv')
                            if name in metrics or not score_path.is_file():
                                continue
                            try:
                                metrics[name] = score_metrics(score_path, dataset)
                            except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
                                continue  # The evaluator may still be writing this CSV.
                            print(json.dumps({'experiment': job['experiment'], **metrics[name]}), flush=True)
                            persist()
                        returncode = process.poll()
                        status(state='running' if returncode is None else 'finishing', **job,
                               completed_subsets=sum(m['status'] == 'ok' for m in metrics.values()),
                               evaluable_subsets=sum(d['status'] != 'single_class' for d in datasets),
                               single_class_subsets=sum(d['status'] == 'single_class' for d in datasets),
                               evaluation_log=str(output / 'evaluation.log'))
                        if returncode is not None:
                            process = None
                            if returncode:
                                raise RuntimeError(f"Evaluation {job['experiment']:02d} exited {returncode}; see {output / 'evaluation.log'}")
                            break
                        time.sleep(15)
                for dataset in remaining:
                    if dataset['subset'] not in metrics:
                        metrics[dataset['subset']] = score_metrics(score_dir / (dataset['subset'] + '.csv'), dataset)
            persist()
            complete.write_text(json.dumps(signature, indent=2) + '\n')
        update_tables(jobs, datasets)
        status(state='complete', experiments=len(jobs), datasets=len(datasets))
    except BaseException as exc:
        if process is not None:
            process.terminate()
            process.wait()
        status(state='failed', error=str(exc))
        raise


if __name__ == '__main__':
    main()
