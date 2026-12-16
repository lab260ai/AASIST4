#!/usr/bin/env python3
"""Three isolated, resumable evaluation series sharing the six-GPU evaluator."""
import argparse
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
from scripts import run_xlsr_evaluation as engine
from scripts.run_augmentation_experiments import write_env

QUEUE = ROOT / 'model-experiments/separate_test_queues_20261129'
SERIES = {
    'ssl_adaptation': {'state': ROOT / 'finetuning-experiments/test_evaluation_20261129',
                       'title': 'Режимы обучения SSL: XLS-R 300M и W2V-BERT', 'models': 10},
    'seed_repeats': {'state': ROOT / 'model-experiments/aasist_seed_test_evaluation_20261129',
                     'title': 'AASIST1 и AASIST4: независимые seed 42/43', 'models': 4},
    'antideepfake': {'state': ROOT / 'model-experiments/antideepfake_test_evaluation_20261129',
                     'title': 'Внешние AntiDeepfake XLS-R 2B NDA и XLS-R 1B', 'models': 2},
}
BASE_MANIFEST = engine.manifest


def seed_checkpoints():
    from scripts.run_aasist_seed_repeats import JOBS, MODELS, STATE
    jobs = []
    for profile in JOBS:
        completed = json.loads((STATE / f"{profile['number']:02d}.completed.json").read_text())
        if completed['job'] != profile:
            raise ValueError('Seed run definition changed')
        run = Path(completed['output_directory'])
        metadata = run / 'checkpoints/best.json'; best = json.loads(metadata.read_text())
        if completed['best'] != best:
            raise ValueError('Seed checkpoint selection changed')
        checkpoint = metadata.parent / best['checkpoint']; weights = checkpoint / 'pytorch_model_fsdp.bin'
        config_path = run / '.hydra/config.yaml'; cfg = OmegaConf.load(config_path)
        definition = MODELS[profile['model']]
        expected_head = 'aasist_classic' if profile['model'] == 'aasist1' else 'kanaasist'
        if (int(cfg.train.seed) != profile['seed'] or cfg.train.fsdp_buffer_dtype != 'float32' or
            cfg.model.config.aasist.name != expected_head or
            cfg.model.config.ssl_encoder.params.model_name_or_path != definition['model_id']):
            raise ValueError(f'Unexpected seed-run configuration: {config_path}')
        if not weights.is_file():
            raise FileNotFoundError(weights)
        jobs.append({'experiment': profile['number'], 'profile': f"{profile['model']}_seed{profile['seed']}",
            'run_name': profile['run_name'], 'training_seed': profile['seed'],
            'checkpoint': str(checkpoint), 'best_step': best['step'],
            'validation_eer_percent': best['overall_eer'], 'model_id': definition['model_id'],
            'hf_cache': definition['cache'], 'inference_buffer_dtype': 'float32',
            'evaluation_entrypoint': 'evaluation/precision_aware_evaluation.py',
            'model_config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
            'weights_size': weights.stat().st_size, 'weights_mtime_ns': weights.stat().st_mtime_ns})
    return jobs


def external_checkpoints():
    state = SERIES['antideepfake']['state']
    subprocess.run([sys.executable, str(ROOT / 'scripts/prepare_antideepfake_checkpoints.py')], check=True)
    return json.loads((state / 'prepared_checkpoints.json').read_text())


def selected_checkpoints(series):
    if series == 'ssl_adaptation':
        from scripts.run_ssl_adaptation_evaluation import selected_checkpoints as original_selection
        return original_selection()
    if series == 'seed_repeats':
        return seed_checkpoints()
    return external_checkpoints()


def series_manifest(series):
    evaluation, datasets, _ = BASE_MANIFEST()
    state = SERIES[series]['state']
    protocol = json.loads((state / 'test_manifest.json').read_text()); protocol.pop('sha256')
    protocol['series'] = series
    protocol['numerical_protocol'] = (
        'Historical BF16 FSDP buffers, matching original SSL-adaptation training' if series == 'ssl_adaptation'
        else 'FP32 FSDP buffers; seeded AASIST checkpoints also retain FP32 BatchNorm computation')
    protocol['checkpoint_selection'] = 'Best validation EER for our models; exact pinned published weights for external models'
    protocol['single_class_policy'] = 'All samples are scored; undefined EER/minDCF/CLLR are null'
    if series == 'antideepfake':
        # These are known/potential training overlaps, not an exhaustive OOD guarantee.
        overlap = []
        for dataset in datasets:
            name = dataset['subset']
            reason = ('ASVspoof is in the published training-corpus list' if name.startswith('asvspoof')
                else 'Libri-based corpus explicitly listed by the authors' if name in ('librivoc_test', 'cdadd_test', 'sonar')
                else 'DFADD/DFAAD name match; inspect corpus provenance' if name == 'dfaad_test' else '')
            overlap.append({'subset': name, 'interpretation': 'known_or_potential_training_overlap' if reason
                else 'author_ood_reference' if name == 'itw' else 'overlap_not_established',
                'reason': reason or ('In-the-Wild is an author OOD reference' if name == 'itw' else 'Not established from corpus names alone')})
        protocol['training_overlap_annotations'] = overlap
        engine.shared.write_csv(state / 'dataset_overlap.csv', overlap, ['subset', 'interpretation', 'reason'])
        for path in ('models/antideepfake.py', 'scripts/prepare_antideepfake_checkpoints.py'):
            protocol['source_sha256'][path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    for path in ('scripts/run_separate_test_evaluations.py', 'evaluation/precision_aware_evaluation.py',
                 'utils/fsdp_precision.py', 'models/aasist_classic.py', 'models/ssl_training.py',
                 'models/wrappers.py', 'models/registry/registry.py'):
        protocol['source_sha256'][path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    engine.shared.atomic_json(state / 'test_manifest.json', {**protocol, 'sha256': digest})
    return evaluation, datasets, digest


def update_tables(series, jobs, datasets):
    state = SERIES[series]['state']; rows, matrix = [], []
    for job in jobs:
        path = state / f"{job['experiment']:02d}/results.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        row = {'experiment': job['experiment'], 'profile': job['profile']}
        for metric in result['metrics']:
            rows.append({'experiment': job['experiment'], 'profile': job['profile'], **metric})
            row[metric['subset']] = metric['eer_percent'] if metric['status'] == 'ok' else 'N/A'
        matrix.append(row)
    if rows:
        engine.shared.write_csv(state / 'metrics.csv', rows, ['experiment', 'profile', 'subset', 'partition',
            'samples', 'bonafide', 'spoof', 'status', 'eer_percent', 'min_dcf', 'cllr', 'score_csv', 'reason'])
        engine.shared.write_csv(state / 'eer_matrix.csv', matrix,
            ['experiment', 'profile'] + [dataset['subset'] for dataset in datasets])
    lines = [f"# {SERIES[series]['title']}", '',
        'Новый отдельный прогон от 2026-11-29 через исходный `evaluation/eval.sh`. '
        'Все 26 исходных CSV: 18 test и 8 reference/dev. Mono, 16 kHz, preemphasis, '
        'random crop/pad 64600; TTA/window slicing выключены. '
        'Сохраняются оба исходных logit каждого аудио, включая одноклассовые CSV. '
        'EER указан в процентах; N/A — один класс; — — набор ещё не завершён.', '',
        ('Численный протокол прошлой SSL-серии сохранён: BF16-буферы.' if series == 'ssl_adaptation'
         else 'FP32-буферы FSDP; для seed-моделей сохранён FP32 BatchNorm, как при обучении.'), '']
    for partition, title in [('test', 'Тестовые наборы'), ('reference_dev', 'Дополнительные dev-наборы')]:
        names = [d['subset'] for d in datasets if d['partition'] == partition]
        lines += [f'## {title}', '', '| Модель | ' + ' | '.join(names) + ' |',
                  '|---|' + '|'.join(['---:'] * len(names)) + '|']
        for job in jobs:
            row = next((r for r in matrix if r['experiment'] == job['experiment']), {})
            values = [f"{row[n]:.4f}" if isinstance(row.get(n), (int, float)) else str(row.get(n, '—')) for n in names]
            lines.append(f"| {job['profile']} | " + ' | '.join(values) + ' |')
        lines.append('')
    lines += ['Скоры: `<номер>/scores/<subset>.csv`; колонки '
              '`audio_path,score_spoof,score_bonafide,label`. Проверяются число строк, '
              'исходный порядок путей, метки и конечность logits. Веса остаются неизменными. '
              'Checkpoint fingerprints и подписи CSV: experiments.json/test_manifest.json.', '']
    if series == 'antideepfake':
        lines += ['## Протокол внешних моделей и пересечения с обучением', '',
            'Используются опубликованные XLS-R + average pooling + Linear(2) без дообучения. '
            'После общего load_audio/preemphasis/crop применяется рекомендованная авторами LayerNorm волны. '
            'Скор bonafide — real logit (индекс 1). Batch size и revision фиксируются отдельно для каждой модели.', '',
            'В карточках перечислены обучающие/in-domain корпуса, включая ASVspoof и Libri-based наборы. '
            'Их результаты нельзя интерпретировать как независимую OOD-оценку. '
            'Наши 26 CSV сохраняются полностью; отдельные пометки находятся в dataset_overlap.csv. '
            'Отсутствие совпадения имени не доказывает отсутствие пересечения.', '',
            'Источники: [XLS-R-2B NDA](https://huggingface.co/SpeechAntiSpoofingBenchmarks/XLS-R-2B-AntiDeepfake-NDA), '
            '[XLS-R-1B](https://huggingface.co/SpeechAntiSpoofingBenchmarks/XLS-R-1B-AntiDeepfake).', '']
    path = state / 'results.md'; temp = path.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines)); temp.replace(path)


def run_series(series):
    state = SERIES[series]['state']
    engine.STATE = state
    engine.selected_checkpoints = lambda: selected_checkpoints(series)
    engine.manifest = lambda: series_manifest(series)
    engine.update_tables = lambda jobs, datasets: update_tables(series, jobs, datasets)
    engine.main()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--series', choices=['all', *SERIES], default='all')
    series = parser.parse_args().series
    os.chdir(ROOT); QUEUE.mkdir(parents=True, exist_ok=True)
    if series != 'all':
        run_series(series)
        return
    lock = (QUEUE / '.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = QUEUE / 'source.env'
    if not source.exists():
        source.write_bytes((ROOT / '.env').read_bytes()); source.chmod(0o600)
    completed = []
    for name, definition in SERIES.items():
        state = definition['state']; state.mkdir(parents=True, exist_ok=True)
        if not (state / 'launch.env').exists():
            write_env(source, state / 'launch.env', {})
        if not (state / 'status.json').exists():
            engine.shared.atomic_json(state / 'status.json', {'state': 'queued', 'series': name,
                'experiments': definition['models'], 'updated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    for name, definition in SERIES.items():
        engine.shared.atomic_json(QUEUE / 'status.json', {'state': 'running', 'active_series': name,
            'completed_series': completed, 'series_order': list(SERIES), 'total_models': 16,
            'active_status': str(definition['state'] / 'status.json'),
            'updated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
        with (definition['state'] / 'runner.log').open('a') as log:
            result = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--series', name],
                stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            engine.shared.atomic_json(QUEUE / 'status.json', {'state': 'failed', 'series': name,
                'exit_code': result.returncode, 'completed_series': completed})
            raise RuntimeError(f'Test series {name} failed; see {definition["state"] / "runner.log"}')
        completed.append(name)
    engine.shared.atomic_json(QUEUE / 'status.json', {'state': 'complete', 'completed_series': completed,
        'models': 16, 'updated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})


if __name__ == '__main__':
    main()
