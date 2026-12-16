#!/usr/bin/env python3
"""Evaluate augmentation combinations 06–12 through the existing all-CSV queue."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf
from scripts import run_xlsr_evaluation as engine
from scripts.run_augmentation_combinations import JOBS, STATE as TRAIN_STATE

STATE = ROOT / 'augmentation-experiments/test_evaluation_combinations_20261103'
BASE_MANIFEST = engine.manifest


def selected_checkpoints():
    jobs = []
    for profile in JOBS:
        completed = json.loads((TRAIN_STATE / f"{profile['number']:02d}.completed.json").read_text())
        if completed['job'] != profile:
            raise ValueError(f"Changed experiment definition: {profile['name']}")
        run = Path(completed['output_directory'])
        metadata = run / 'checkpoints/best.json'
        best = json.loads(metadata.read_text())
        if best != completed['best']:
            raise ValueError(f'Best checkpoint metadata changed: {metadata}')
        checkpoint = metadata.parent / best['checkpoint']
        weights = checkpoint / 'pytorch_model_fsdp.bin'
        if not weights.is_file():raise FileNotFoundError(weights)
        cfg_path = run / '.hydra/config.yaml'
        cfg = OmegaConf.load(cfg_path)
        if cfg.model.config.ssl_encoder.params.model_name_or_path != 'facebook/wav2vec2-xls-r-300m':
            raise ValueError(f'Unexpected encoder: {cfg_path}')
        if bool(cfg.model.config.feature_augmentation) != profile['specaugment']:
            raise ValueError(f'Wrong feature masking configuration: {cfg_path}')
        jobs.append({'experiment': profile['number'], 'profile': profile['name'],
                     'run_name': completed['run_name'], 'checkpoint': str(checkpoint),
                     'best_step': best['step'], 'validation_eer_percent': best['overall_eer'],
                     'model_id': 'facebook/wav2vec2-xls-r-300m',
                     'hf_cache': '/data/home/maslov/.cache/huggingface',
                     'model_config_sha256': hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
                     'weights_size': weights.stat().st_size, 'weights_mtime_ns': weights.stat().st_mtime_ns})
    return jobs


def manifest():
    evaluation, datasets, _ = BASE_MANIFEST()
    protocol = json.loads((STATE / 'test_manifest.json').read_text()); protocol.pop('sha256')
    for source in ('scripts/run_combination_evaluation.py', 'scripts/run_augmentation_combinations.py',
                   'models/wrappers.py', 'models/registry/registry.py'):
        protocol['source_sha256'][source] = hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    engine.shared.atomic_json(STATE / 'test_manifest.json', {**protocol, 'sha256': digest})
    return evaluation, datasets, digest


def update_tables(jobs, datasets):
    rows, matrix = [], []
    for job in jobs:
        path = STATE / f"{job['experiment']:02d}/results.json"
        if not path.exists():continue
        result = json.loads(path.read_text()); row = {'experiment': job['experiment'], 'profile': job['profile']}
        for metric in result['metrics']:
            rows.append({'experiment': job['experiment'], 'profile': job['profile'], **metric})
            row[metric['subset']] = metric['eer_percent'] if metric['status'] == 'ok' else 'N/A'
        matrix.append(row)
    if rows:
        engine.shared.write_csv(STATE / 'metrics.csv', rows,
            ['experiment', 'profile', 'subset', 'partition', 'samples', 'bonafide', 'spoof',
             'status', 'eer_percent', 'min_dcf', 'cllr', 'score_csv', 'reason'])
        engine.shared.write_csv(STATE / 'eer_matrix.csv', matrix,
            ['experiment', 'profile'] + [d['subset'] for d in datasets])
    report = ['# Тестирование семи комбинаций аугментаций XLS-R 300M', '',
              'Последовательная оценка лучших validation-checkpoints 06–12 через исходный `evaluation/eval.sh`. '
              'Все 26 CSV включены: 18 test и 8 дополнительных dev-наборов. '
              'EER в процентах; `—` означает незавершённый набор, `N/A` — один класс.', '',
              'Аудиопротокол сохранён: исходные EvalDataset/load_audio, mono, resample 16 kHz, preemphasis, '
              'random crop/pad до 64600 отсчётов; TTA и window slicing отключены. '
              'SpecAugment автоматически неактивен в model.eval(). Сохраняются исходные logits обоих классов.', '',
              'Одноклассовые наборы тоже полностью оцениваются и идут первыми. '
              'EER/minDCF/CLLR для них null в JSON; их score CSV обязательны.', '']
    for partition, title in [('test', 'Тестовые наборы'), ('reference_dev', 'Дополнительные dev-наборы')]:
        names = [d['subset'] for d in datasets if d['partition'] == partition]
        report += [f'## {title}', '', '| Эксперимент | ' + ' | '.join(names) + ' |',
                   '|---|' + '|'.join(['---:'] * len(names)) + '|']
        for job in jobs:
            row = next((r for r in matrix if r['experiment'] == job['experiment']), {})
            values = [f"{row[n]:.4f}" if isinstance(row.get(n), (int, float)) else str(row.get(n, '—')) for n in names]
            report.append(f"| {job['experiment']:02d} {job['profile']} | " + ' | '.join(values) + ' |')
        report.append('')
    report += ['## Скоры и контроль полноты', '',
               'Скоры: `06/scores/<subset>.csv` … `12/scores/<subset>.csv`. '
               'Колонки: `audio_path,score_spoof,score_bonafide,label`. '
               'Проверяются количество строк, исходный порядок путей, метки и конечность всех скоров. '
               'Исходный загрузчик заменяет нечитаемое аудио тишиной; события остаются в evaluation.log.', '',
               'Параметры checkpoint и подписи входов: experiments.json/test_manifest.json. '
               'Метрики и score CSV сохраняются локально, MLOP в noop-режиме. '
               'Логи отдельных моделей: `06/evaluation.log` … `12/evaluation.log`.', '']
    temporary = STATE / 'results.md.tmp'; temporary.write_text('\n'.join(report)); temporary.replace(STATE / 'results.md')


if __name__ == '__main__':
    engine.STATE = STATE
    engine.selected_checkpoints = selected_checkpoints
    engine.manifest = manifest
    engine.update_tables = update_tables
    try:
        engine.main()
    except BaseException as exc:
        if STATE.exists():engine.status(state='failed', error=str(exc))
        raise
