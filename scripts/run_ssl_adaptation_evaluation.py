#!/usr/bin/env python3
"""Evaluate all ten best SSL adaptation checkpoints on the default test CSVs."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf
from scripts import run_xlsr_evaluation as engine
from scripts.run_ssl_adaptation import JOBS, ENCODERS, STATE as TRAIN_STATE

STATE = ROOT / 'finetuning-experiments/test_evaluation_20261107'
BASE_MANIFEST = engine.manifest


def selected_checkpoints():
    jobs = []
    for job in JOBS:
        completed = json.loads((TRAIN_STATE / f"{job['number']:02d}.completed.json").read_text())
        if completed['job'] != job:raise ValueError('Changed training job')
        run = Path(completed['output_directory']); metadata = run / 'checkpoints/best.json'
        best = json.loads(metadata.read_text()); checkpoint = metadata.parent / best['checkpoint']
        if best != completed['best']:raise ValueError('Best checkpoint changed')
        weights = checkpoint / 'pytorch_model_fsdp.bin'
        if not weights.is_file():raise FileNotFoundError(weights)
        cfg_path = run / '.hydra/config.yaml'; cfg = OmegaConf.load(cfg_path)
        if cfg.model.config.ssl_training.mode != job['mode']:raise ValueError('Wrong SSL training policy')
        definition = ENCODERS[job['encoder']]
        if cfg.model.config.ssl_encoder.params.model_name_or_path != definition['model_id']:
            raise ValueError('Wrong encoder')
        jobs.append({'experiment': job['number'], 'profile': f"{job['encoder']}_{job['mode']}",
            'run_name': job['run_name'], 'checkpoint': str(checkpoint), 'best_step': best['step'],
            'validation_eer_percent': best['overall_eer'], 'model_id': definition['model_id'],
            'hf_cache': definition['cache'], 'model_config_sha256': hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
            'weights_size': weights.stat().st_size, 'weights_mtime_ns': weights.stat().st_mtime_ns})
    return jobs


def manifest():
    evaluation, datasets, _ = BASE_MANIFEST()
    protocol = json.loads((STATE / 'test_manifest.json').read_text()); protocol.pop('sha256')
    for source in ('scripts/run_ssl_adaptation_evaluation.py', 'scripts/run_ssl_adaptation.py',
                   'models/ssl_training.py', 'models/wrappers.py', 'models/registry/registry.py'):
        protocol['source_sha256'][source] = hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    engine.shared.atomic_json(STATE / 'test_manifest.json', {**protocol, 'sha256': digest})
    return evaluation, datasets, digest


def update_tables(jobs, datasets):
    rows, matrix = [], []
    for job in jobs:
        p = STATE / f"{job['experiment']:02d}/results.json"
        if not p.exists():continue
        result = json.loads(p.read_text()); row = {'experiment': job['experiment'], 'profile': job['profile']}
        for metric in result['metrics']:
            rows.append({'experiment': job['experiment'], 'profile': job['profile'], **metric})
            row[metric['subset']] = metric['eer_percent'] if metric['status'] == 'ok' else 'N/A'
        matrix.append(row)
    if rows:
        engine.shared.write_csv(STATE / 'metrics.csv', rows, ['experiment', 'profile', 'subset', 'partition',
            'samples', 'bonafide', 'spoof', 'status', 'eer_percent', 'min_dcf', 'cllr', 'score_csv', 'reason'])
        engine.shared.write_csv(STATE / 'eer_matrix.csv', matrix, ['experiment', 'profile'] + [d['subset'] for d in datasets])
    lines = ['# Тестирование режимов обучения SSL: XLS-R 300M и W2V-BERT', '',
        'Лучшие validation-checkpoints; исходный evaluation/eval.sh и все default 26 CSV. '
        'Mono, 16 kHz, preemphasis, random crop/pad 64600; TTA/window slicing выключены. '
        'Скоры каждого аудио сохранены, включая одноклассовые наборы (их метрики N/A/null). '
        'Принимаются только полные CSV с исходными путями/метками и конечными logits.', '']
    for partition, title in [('test', 'Тестовые наборы'), ('reference_dev', 'Дополнительные dev-наборы')]:
        names = [d['subset'] for d in datasets if d['partition'] == partition]
        lines += [f'## {title}', '', '| Модель / режим | ' + ' | '.join(names) + ' |', '|---|' + '|'.join(['---:'] * len(names)) + '|']
        for job in jobs:
            row = next((r for r in matrix if r['experiment'] == job['experiment']), {})
            values = [f"{row[n]:.4f}" if isinstance(row.get(n), (int, float)) else str(row.get(n, '—')) for n in names]
            lines.append(f"| {job['profile']} | " + ' | '.join(values) + ' |')
        lines.append('')
    lines += ['Скоры: `01/scores/<subset>.csv` … `10/scores/<subset>.csv`; поля '
              '`audio_path,score_spoof,score_bonafide,label`. Идентификаторы моделей, checkpoints '
              'и подписи CSV находятся в experiments.json/test_manifest.json. '
              'MLOP работает в noop, все результаты локальные.', '']
    p = STATE / 'results.md.tmp'; p.write_text('\n'.join(lines)); p.replace(STATE / 'results.md')


if __name__ == '__main__':
    engine.STATE = STATE; engine.selected_checkpoints = selected_checkpoints
    engine.manifest = manifest; engine.update_tables = update_tables
    try:engine.main()
    except BaseException as exc:
        if STATE.exists():engine.status(state='failed', error=str(exc))
        raise
