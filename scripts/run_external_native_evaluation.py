#!/usr/bin/env python3
"""Sequential four-model queue, with six independent author-protocol replicas."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.external_native_common import (STATE, OLD, JOBS, AUTHOR_ROOT, AUTHOR_REVISION,
    FAIRSEQ_ROOT, FAIRSEQ_REVISION, atomic_json, timestamp, file_hash, weights_path,
    source_dir, ssl_config, protocol, label)


def status(**values):
    atomic_json(STATE / 'status.json', dict(updated_at=timestamp(), **values))


def make_manifest():
    original = json.loads((OLD / 'test_manifest.json').read_text())
    priority = ['add2022_test', 'add23_track12_r1', 'add23_track12_r2', 'itw']
    datasets = sorted(original['datasets'], key=lambda d: (0, priority.index(d['subset']))
                      if d['subset'] in priority else (1 if d['partition'] == 'test' else 2,
                                                     original['datasets'].index(d)))
    for dataset in datasets:
        if file_hash(dataset['annot_path']) != dataset['sha256']:
            raise ValueError(f"Test CSV changed: {dataset['subset']}")
    source_paths = [ROOT / 'evaluation/external_native.py', ROOT / 'scripts/external_native_common.py',
                    AUTHOR_ROOT / 'models/W2V.py', AUTHOR_ROOT / 'models/W2V_configs.py',
                    AUTHOR_ROOT / 'models/oc_softmax.py', AUTHOR_ROOT / 'dataio/dataio.py',
                    AUTHOR_ROOT / 'evaluation.py']
    source_paths.extend(sorted((ROOT / 'local/vendor/external-native-deps/einops').rglob('*.py')))
    for job in JOBS:
        if job['family'] == 'df_arena':
            source_paths.extend(source_dir(job) / name for name in
                                ['backbone.py', 'conformer.py', 'feature_extraction_antispoofing.py', 'config.json'])
            source_paths.append(ssl_config(job))
    sources = {str(path.relative_to(ROOT)): file_hash(path) for path in source_paths}
    jobs = [dict(**job, weights=str(weights_path(job)), protocol=protocol(job),
                 weights_mtime_ns=weights_path(job).stat().st_mtime_ns) for job in JOBS]
    payload = dict(datasets=datasets, jobs=jobs, author_revision=AUTHOR_REVISION,
                   fairseq_revision=FAIRSEQ_REVISION, source_sha256=sources,
                   packages={name: importlib.metadata.version(name) for name in
                             ['torch', 'torchaudio', 'transformers', 'librosa', 'numpy', 'safetensors']},
                   parallelism='Six independent GPU replicas of one model at a time; batch size one',
                   single_class_policy='Keep all rows and scores; undefined EER is null',
                   invalid_audio_policy='Keep original row with explicit error and null scores; report coverage')
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    payload['sha256'] = digest
    path = STATE / 'manifest.json'
    if path.exists() and json.loads(path.read_text())['sha256'] != digest:
        raise ValueError('Native evaluation inputs changed; use a separate output directory')
    atomic_json(path, payload)
    return payload


def merge_subset(job, dataset, signature, world):
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    output = STATE / f"{job['number']:02d}"
    destination = output / 'scores' / (dataset['subset'] + '.csv')
    directory = output / 'parts' / dataset['subset']
    if any(not (directory / f'rank{rank}.completed.json').exists() for rank in range(world)):
        return None
    frames = []
    for rank in range(world):
        meta = json.loads((directory / f'rank{rank}.completed.json').read_text())
        if meta['signature'] != signature:raise ValueError('Shard signature mismatch')
        frame = pd.read_csv(directory / f'rank{rank}.csv')
        if len(frame) != meta['rows']:raise ValueError('Shard row count mismatch')
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True).sort_values('row_index')
    source = pd.read_csv(dataset['annot_path'])
    if (not np.array_equal(frame.row_index.to_numpy(), np.arange(len(source))) or
        frame.audio_path.tolist() != source.audio_path.tolist() or
        frame.label.tolist() != source.label.map(label).tolist()):
        raise ValueError(f"Source alignment failed: {dataset['subset']}")
    valid = frame.status == 'ok'
    scores = frame.loc[valid, ['logit_spoof', 'logit_bonafide', 'score_spoof', 'score_bonafide']].to_numpy()
    if not np.isfinite(scores).all():raise ValueError('Non-finite valid scores')
    if not np.allclose(scores[:, 2:].sum(1), 1, atol=2e-6):raise ValueError('Invalid probabilities')
    if not np.allclose(scores[:, 3], expit(scores[:, 1] - scores[:, 0]), atol=2e-7):
        raise ValueError('Saved probabilities do not correspond to raw logits')
    if (~valid).any() and (frame.loc[~valid, 'error'].isna().any() or
                          frame.loc[~valid, ['score_spoof', 'score_bonafide']].notna().any().any()):
        raise ValueError('Invalid audio must retain an explicit error and null scores')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp'); frame.to_csv(temporary, index=False); temporary.replace(destination)
    metric = dict(subset=dataset['subset'], partition=dataset['partition'], samples=len(frame),
                  scored=int(valid.sum()), invalid_audio=int((~valid).sum()),
                  bonafide=int((frame.loc[valid, 'label'] == 1).sum()),
                  spoof=int((frame.loc[valid, 'label'] == 0).sum()), score_csv=str(destination))
    metric.update(eer_percent=None, status='single_class')
    if metric['bonafide'] and metric['spoof']:
        spec = importlib.util.spec_from_file_location('_antideepfake_author_metrics', AUTHOR_ROOT / 'evaluation.py')
        author = importlib.util.module_from_spec(spec); spec.loader.exec_module(author)
        result = author.compute_metrics(frame.loc[valid, 'label'].to_numpy(), scores[:, :2].astype('float32'))
        metric.update(status='ok', eer_percent=float(result['eer'] * 100),
                      eer_threshold=float(result['eer_threshold']), roc_auc=float(result['roc_auc']))
    # The author-compatible raw-logit file is an additional export, not a replacement.
    native = output / 'author_scores' / (dataset['subset'] + '.csv'); native.parent.mkdir(exist_ok=True)
    export = pd.DataFrame(dict(ID=frame.loc[valid, 'row_index'].to_numpy(),
        Score=[str([float(a), float(b)]) for a, b in
               zip(frame.loc[valid, 'logit_spoof'], frame.loc[valid, 'logit_bonafide'])],
        Label=frame.loc[valid, 'label'].to_numpy()))
    temporary = native.with_suffix('.tmp'); export.to_csv(temporary, index=False); temporary.replace(native)
    return metric


def reports(manifest):
    import pandas as pd
    rows, matrix = [], []
    for job in JOBS:
        path = STATE / f"{job['number']:02d}/results.json"
        metrics = json.loads(path.read_text())['metrics'] if path.exists() else []
        matrix.append(dict(model=job['profile'], **{m['subset']:m['eer_percent'] for m in metrics}))
        rows.extend(dict(model=job['profile'], **m) for m in metrics)
    pd.DataFrame(matrix).to_csv(STATE / 'eer_matrix.csv', index=False)
    if rows:pd.DataFrame(rows).to_csv(STATE / 'metrics.csv', index=False)
    lines = ['# Внешние модели: авторский инференс', '',
        'Новый прогон от 2026-12-01. Все четыре системы работают в FP32, batch size 1. '
        'Шесть GPU оценивают разные записи независимо. EER (%) считается авторским evaluation.py '
        'по softmax(logits)[bonafide]. Старый прогон с preemphasis и случайным 4-секундным crop сохранён отдельно.', '',
        '| Семейство | Вход |', '|---|---|',
        '| AntiDeepfake | torchaudio, mono, resample 16 kHz, полная запись, LayerNorm; без crop/pad/preemphasis |',
        '| DF_Arena | librosa.load(sr=16000), авторский feature extractor: первые 64600 отсчётов, tile-repeat коротких; без LayerNorm/preemphasis |', '',
        'Исходные CSV совпадают с предыдущим тестом: 18 test и 8 reference/dev. '
        'Одноклассовые наборы сохраняются полностью, EER — N/A. Нечитаемые/пустые файлы '
        'остаются строками с явной ошибкой и null-скорами; тишина вместо них не подставляется. '
        'Coverage и invalid_audio указаны в metrics.csv. При OOM полная запись повторяется на CPU в FP32.', '',
        'Используется исходный models/W2V.py из AntiDeepfake, а для DF_Arena — оригинальные '
        'backbone.py/conformer.py/feature_extraction_antispoofing.py из Speech-Arena-2025 '
        '(зеркало 500M не содержит всех этих файлов). Загружаются именно веса четырёх запрошенных '
        'SpeechAntiSpoofingBenchmarks моделей; SHA256 и строгая совместимость тензоров проверяются.', '']
    if (STATE / 'execution_fast.json').exists():
        lines[2] = ('Прогон от 2026-12-01 продолжен 2026-12-02 с ускорением. Готовые скоры сохранены. '
                    'Шесть независимых GPU, батчи до 16; исходная загрузка аудио и длины записей сохранены. '
                    'Входы/веса/выходы FP32; линейные слои — Triton TF32x3 с FP32-аккумуляцией. '
                    'Это численно проверенная оптимизация, а не побитово идентичный запуск. '
                    'Паритет скоров и скорости: fast_benchmark_02/03/04.json. '
                    'Исходный manifest.json описывает базовый запуск; execution_fast.json — изменения исполнения '
                    'и границу сохранённых результатов. EER считается исходным авторским evaluation.py.')
        lines = [line.replace('При OOM полная запись повторяется на CPU в FP32.',
                             'При OOM батч уменьшается на GPU. Длинные записи считаются целиком с SDPA; '
                             'скрытого перехода на CPU нет.') for line in lines]
    for partition, title in [('test', 'Тестовые наборы'), ('reference_dev', 'Дополнительные dev-наборы')]:
        names = [d['subset'] for d in manifest['datasets'] if d['partition'] == partition]
        lines += [f'## {title}', '', '| Модель | ' + ' | '.join(names) + ' |',
                  '|---|' + '|'.join(['---:'] * len(names)) + '|']
        for row in matrix:
            values = ['—' if name not in row else 'N/A' if row[name] is None else f'{row[name]:.4f}' for name in names]
            lines.append('| ' + row['model'] + ' | ' + ' | '.join(values) + ' |')
        lines.append('')
    lines += ['Скоры: `<номер>/scores/<subset>.csv` — оба logit, обе вероятности, label, '
              'row_index, путь, статус и ошибка. `<номер>/author_scores/` — дополнительный '
              'формат авторов ID/Score/Label только для успешно считанных записей. '
              'Основной CSV содержит все исходные строки, включая ошибки. '
              'Индекс строки сохраняет соответствие исходному CSV.', '',
              'Разные обучающие корпуса и протоколы систем необходимо учитывать при сравнении. '
              'Предыдущие пометки о пересечениях AntiDeepfake доступны в '
              '../antideepfake_test_evaluation_20261129/dataset_overlap.csv.', '',
              'Источники: [AntiDeepfake](https://github.com/nii-yamagishilab/AntiDeepfake), '
              '[DF_Arena 1B](https://huggingface.co/SpeechAntiSpoofingBenchmarks/DF_Arena_1B_V_1), '
              '[DF_Arena 500M](https://huggingface.co/SpeechAntiSpoofingBenchmarks/DF_Arena_500M_V_1).', '']
    temp = STATE / 'results.md.tmp'; temp.write_text('\n'.join(lines)); temp.replace(STATE / 'results.md')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--fast', action='store_true', help='Use separately audited batched execution and resume existing scores')
    args = parser.parse_args()
    os.chdir(ROOT); STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / '.queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    weights = STATE / 'weights_status.json'
    while True:
        w = json.loads(weights.read_text()) if weights.exists() else {}
        if w.get('state') == 'complete':break
        if w.get('state') == 'failed':raise RuntimeError('Weight preparation failed; see prefetch.log')
        status(state='waiting_for_weights', models=4); time.sleep(10)
    manifest = make_manifest()
    if args.fast:
        execution = json.loads((STATE / 'execution_fast.json').read_text())
        if execution['base_manifest_sha256'] != manifest['sha256']:
            raise ValueError('Fast execution input signature mismatch')
        for path, digest in execution['source_sha256'].items():
            if file_hash(ROOT / path) != digest:
                raise ValueError(f'Fast execution source changed: {path}')
        for job in JOBS:
            if (STATE / f"{job['number']:02d}/completed.json").exists():continue
            benchmark = json.loads((STATE / f"fast_benchmark_{job['number']:02d}.json").read_text())
            if benchmark.get('status') != 'passed' or benchmark['linear_backend'] != 'tf32x3':
                raise ValueError('Fast execution lacks passing parity evidence')
    elif (STATE / 'execution_fast.json').exists():
        raise ValueError('This output has fast execution lineage; resume with --fast')
    reports(manifest)
    if args.prepare_only:return
    from scripts.run_augmentation_experiments import write_env
    processes = []
    try:
        for job in JOBS:
            output = STATE / f"{job['number']:02d}"; output.mkdir(exist_ok=True)
            complete = output / 'completed.json'
            if complete.exists():
                if json.loads(complete.read_text())['signature'] != manifest['sha256']:
                    raise ValueError('Completed model signature changed')
                continue
            name = job['profile'] + '_author_inference_20261201'
            write_env(ROOT / '.env', ROOT / '.env', dict(WANDB_RUN_NAME=name, MLOP_RUN=name))
            env = os.environ.copy(); env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_RUN_NAME=name, MLOP_RUN=name,
                TRITON_CACHE_DIR=str(ROOT / 'local/cache/external_native_triton'))
            saved = output / 'results.json'
            metrics = json.loads(saved.read_text())['metrics'] if saved.exists() else []
            if saved.exists() and json.loads(saved.read_text())['signature'] != manifest['sha256']:
                raise ValueError('Partial results signature changed')
            processes = []
            for rank in range(6):
                worker_env = dict(env, CUDA_VISIBLE_DEVICES=str(rank))
                log = (output / f'rank{rank}.log').open('a')
                process = subprocess.Popen([sys.executable, '-u', str(ROOT / ('evaluation/external_native_fast.py' if args.fast else 'evaluation/external_native.py')),
                    '--job', str(job['number']), '--rank', str(rank), '--world', '6'],
                    cwd=ROOT, env=worker_env, stdout=log, stderr=subprocess.STDOUT)
                log.close(); processes.append(process)
            while True:
                for dataset in manifest['datasets']:
                    if any(m['subset'] == dataset['subset'] for m in metrics):continue
                    metric = merge_subset(job, dataset, manifest['sha256'], 6)
                    if metric is not None:
                        metrics.append(metric)
                        atomic_json(saved, dict(signature=manifest['sha256'], metrics=metrics))
                        reports(manifest)
                codes = [p.poll() for p in processes]
                if any(code is not None and code != 0 for code in codes):
                    raise RuntimeError(f"{job['profile']}: worker failure {codes}; inspect rank logs")
                progress = [json.loads(p.read_text()) for p in sorted(output.glob('progress_rank*.json'))]
                status(state='running', execution='fast_v1' if args.fast else 'author_batch1', current_model=job['profile'], model_number=job['number'], models=4,
                       completed_subsets=len(metrics), total_subsets=len(manifest['datasets']),
                       pids=[p.pid for p in processes], progress=progress)
                if all(code == 0 for code in codes):
                    if len(metrics) != len(manifest['datasets']):raise ValueError('Incomplete model scores')
                    break
                time.sleep(10)
            atomic_json(complete, dict(signature=manifest['sha256'], updated_at=timestamp()))
            processes = []
        status(state='complete', models=4, datasets=26)
    except BaseException as exc:
        for process in processes:
            if process.poll() is None:process.terminate()
        for process in processes:
            try:process.wait(timeout=30)
            except subprocess.TimeoutExpired:process.kill()
        status(state='failed', error=str(exc)); raise


if __name__ == '__main__':
    main()
