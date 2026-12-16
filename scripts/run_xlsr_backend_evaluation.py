#!/usr/bin/env python3
"""Evaluate the trained last-layer XLS-R NES2Net/Mamba checkpoints via eval.sh."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf
from scripts import run_xlsr_evaluation as engine
from scripts.run_xlsr_backend_experiments import STATE as TRAIN_STATE, SSL_PATH

STATE = ROOT / 'model-experiments/xlsr_backends_test_evaluation_20261207'
BASE_MANIFEST = engine.manifest


def selected_checkpoints():
    jobs = []
    protocol = json.loads((TRAIN_STATE / 'protocol.json').read_text())
    for number, backend, registered in [(1, 'nes2net', 'nes2net'), (2, 'mamba', 'xlsr_mamba_dual')]:
        completed = json.loads((TRAIN_STATE / f'{number:02d}.completed.json').read_text())
        run = Path(completed['output_directory'])
        best = json.loads((run / 'checkpoints/best.json').read_text())
        if best != completed['best']:
            raise ValueError(f'{backend}: best checkpoint metadata changed')
        checkpoint = run / 'checkpoints' / best['checkpoint']
        weights = checkpoint / 'pytorch_model_fsdp.bin'
        config_path = run / '.hydra/config.yaml'
        cfg = OmegaConf.load(config_path)
        model = cfg.model.config
        if (model.aasist.name != registered or model.ssl_encoder.name != 'w2v2'
                or Path(model.ssl_encoder.params.model_name_or_path).resolve() != SSL_PATH.resolve()
                or model.ssl_encoder.params.output_hidden_states
                or cfg.train.fsdp_buffer_dtype != 'float32' or cfg.train.compile_model):
            raise ValueError(f'{backend}: unexpected model/precision configuration')
        for source in [f'models/{"nes2net" if number == 1 else "xlsr_mamba"}.py',
                       'models/ssl_encoders/w2v2.py', 'utils/fsdp_precision.py']:
            if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != protocol['source_sha256'][source]:
                raise ValueError(f'{source}: differs from trained implementation')
        jobs.append(dict(experiment=number, profile=f'xlsr300m_{backend}',
                         run_name=completed['run_name'], checkpoint=str(checkpoint),
                         best_step=best['step'], validation_eer_percent=best['overall_eer'],
                         model_id='facebook/wav2vec2-xls-r-300m',
                         hf_cache='/data/home/maslov/.cache/huggingface',
                         inference_buffer_dtype='float32',
                         evaluation_entrypoint='evaluation/precision_aware_evaluation.py',
                         evaluation_batch_size=48,
                         model_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                         weights_size=weights.stat().st_size, weights_mtime_ns=weights.stat().st_mtime_ns))
    return jobs


def manifest():
    evaluation, datasets, _ = BASE_MANIFEST()
    protocol = json.loads((STATE / 'test_manifest.json').read_text())
    protocol.pop('sha256')
    for source in ['scripts/run_xlsr_backend_evaluation.py', 'evaluation/precision_aware_evaluation.py',
                   'utils/fsdp_precision.py', 'models/nes2net.py', 'models/xlsr_mamba.py',
                   'models/registry/registry.py', 'models/__init__.py']:
        protocol['source_sha256'][source] = hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
    protocol['training_protocol_sha256'] = hashlib.sha256((TRAIN_STATE / 'protocol.json').read_bytes()).hexdigest()
    protocol['precision'] = 'Original six-GPU FSDP BF16 parameters; FP32 buffers and BatchNorm as trained'
    protocol['selection'] = 'Best validation EER checkpoint for each completed training'
    protocol['batch_size_per_gpu'] = 48
    # Require the same annotations as the earlier project-protocol seed evaluations.
    previous = ROOT / 'model-experiments/aasist_seed_test_evaluation_20261129/test_manifest.json'
    if previous.exists():
        old = json.loads(previous.read_text())
        fields = ('subset', 'sha256', 'samples', 'bonafide', 'spoof')
        if {tuple(d[k] for k in fields) for d in old['datasets']} != {tuple(d[k] for k in fields) for d in datasets}:
            raise ValueError('Test annotations differ from the previous seed evaluations')
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    engine.shared.atomic_json(STATE / 'test_manifest.json', {**protocol, 'sha256': digest})
    return evaluation, datasets, digest


def update_tables(jobs, datasets):
    rows, matrix = [], []
    for job in jobs:
        path = STATE / f"{job['experiment']:02d}/results.json"
        metrics = json.loads(path.read_text())['metrics'] if path.exists() else []
        row = dict(experiment=job['experiment'], model=job['profile'])
        for metric in metrics:
            rows.append(dict(experiment=job['experiment'], model=job['profile'], **metric))
            row[metric['subset']] = metric['eer_percent'] if metric['status'] == 'ok' else 'N/A'
        matrix.append(row)
    engine.shared.write_csv(STATE / 'metrics.csv', rows,
        ['experiment', 'model', 'subset', 'partition', 'samples', 'bonafide', 'spoof',
         'status', 'eer_percent', 'min_dcf', 'cllr', 'score_csv', 'reason'])
    engine.shared.write_csv(STATE / 'eer_matrix.csv', matrix,
        ['experiment', 'model'] + [d['subset'] for d in datasets])
    report = ['# XLS-R 300M + NES2Net / Mamba: тестирование', '',
        'Лучшие validation-checkpoints. Исходный `evaluation/eval.sh`, mono 16 kHz, '
        'preemphasis, random crop/pad до 64600 отсчётов; TTA и window slicing выключены. '
        'BF16 параметры, FP32 буферы и BatchNorm, как при обучении. Batch 48 на GPU, 6 GPU.', '',
        'EER в процентах (меньше — лучше). `—`: ещё не завершено. '
        '`N/A`: один класс; все скоры сохранены, EER не определён.', '',
        '| Модель | Best step | Validation EER, % |', '|---|---:|---:|']
    report += [f"| {j['profile']} | {j['best_step']} | {j['validation_eer_percent']:.4f} |" for j in jobs]
    for partition, title in [('test', 'Тестовые наборы'), ('reference_dev', 'Дополнительные dev/reference-наборы')]:
        names = [d['subset'] for d in datasets if d['partition'] == partition]
        report += ['', f'## {title}', '', '| Модель | ' + ' | '.join(names) + ' |',
                   '|---|' + '|'.join(['---:'] * len(names)) + '|']
        for row in matrix:
            values = [f'{row[n]:.4f}' if isinstance(row.get(n), (int, float)) else str(row.get(n, '—')) for n in names]
            report.append('| ' + row['model'] + ' | ' + ' | '.join(values) + ' |')
    report += ['', 'Скоры: `01/scores/<subset>.csv` (NES2Net), `02/scores/<subset>.csv` (Mamba). '
        'Колонки: `audio_path, score_spoof, score_bonafide, label`; скоры — logits. '
        'Проверяются число строк, порядок путей, метки и конечность значений.', '',
        'Исходный загрузчик заменяет нечитаемое аудио тишиной и пишет ошибку в `evaluation.log`. '
        'MLOP работает в noop-режиме, результаты сохраняются локально. '
        'Полная сводка: `metrics.csv`, `eer_matrix.csv`; протокол: `test_manifest.json`.', '']
    tmp = STATE / 'results.md.tmp'
    tmp.write_text('\n'.join(report))
    tmp.replace(STATE / 'results.md')


if __name__ == '__main__':
    engine.STATE = STATE
    engine.selected_checkpoints = selected_checkpoints
    engine.manifest = manifest
    engine.update_tables = update_tables
    engine.main()
