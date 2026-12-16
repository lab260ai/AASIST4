"""Offline fusion and access to the saved individual multi-segment scores."""
import csv
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from utils.evaluation_utils import calculate_minDCF_EER_CLLR

COUNTS = (1, 2, 4, 8, 16, 32)


def atomic_json(path, value):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def prefix_means(scores, counts=COUNTS):
    if scores.ndim != 3 or scores.shape[1:] != (32, 2) or not np.isfinite(scores).all():
        raise ValueError('Expected finite scores shaped (audio, 32, 2)')
    if any(n < 1 or n > 32 for n in counts):
        raise ValueError('Segment counts must be between 1 and 32')
    return np.stack([scores[:, :n].mean(axis=1, dtype=np.float64) for n in counts], axis=1)


def aggregate_model(output, manifest, signature):
    output = Path(output)
    size, chunk_size = manifest['unique_audio_count'], manifest['chunk_size']
    temp = output / 'mean_scores.npy.tmp'
    means = np.lib.format.open_memmap(temp, mode='w+', dtype=np.float64, shape=(size, len(COUNTS), 2))
    fallback_count, unique_counts = 0, np.zeros(33, dtype=np.int64)
    for chunk in range(math.ceil(size / chunk_size)):
        start, end = chunk * chunk_size, min(size, (chunk + 1) * chunk_size)
        with np.load(output / 'chunks' / f'{chunk:07d}.npz') as data:
            if str(data['signature']) != signature or not np.array_equal(data['audio_indices'], np.arange(start, end)):
                raise ValueError(f'Chunk {chunk}: signature or audio coverage mismatch')
            means[start:end] = prefix_means(data['scores'])
            fallback_count += int(np.count_nonzero(data['fallback']))
            unique_counts += np.bincount(data['unique_windows'], minlength=33)
    means.flush()
    del means
    temp.replace(output / 'mean_scores.npy')
    means = np.load(output / 'mean_scores.npy', mmap_mode='r')
    results = []
    for subset in manifest['datasets']:
        with np.load(subset['membership_path']) as members:
            indices, labels = members['audio_indices'], members['labels']
        for position, count in enumerate(COUNTS):
            row = {'subset': subset['subset'], 'partition': subset['partition'], 'segments': count,
                   'samples': len(indices), 'bonafide': int(np.sum(labels)),
                   'spoof': int(len(labels) - np.sum(labels)), 'aggregation': 'mean_model_scores',
                   'status': 'single_class', 'eer_percent': None, 'min_dcf': None, 'cllr': None}
            if np.unique(labels).size == 2:
                dcf, eer, cllr = calculate_minDCF_EER_CLLR(means[indices, position, 1].tolist(), labels.tolist())
                row.update(status='ok', eer_percent=float(eer), min_dcf=float(dcf), cllr=float(cllr))
            results.append(row)
        atomic_json(output / 'results.json', {'signature': signature, 'metrics': results,
                                              'fallback_unique_audio': fallback_count,
                                              'unique_window_histogram': unique_counts.tolist()})
    return results


def update_tables(state, jobs, manifest):
    rows = []
    for job in jobs:
        path = state / job['model'] / 'results.json'
        if path.is_file():
            rows.extend({'model': job['model'], **row} for row in json.loads(path.read_text())['metrics'])
    if rows:
        fields = list(rows[0])
        temp = state / 'metrics.csv.tmp'
        with temp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(state / 'metrics.csv')
    matrix = []
    for job in jobs:
        for count in COUNTS:
            row = {'model': job['model'], 'segments': count}
            for metric in rows:
                if metric['model'] == job['model'] and metric['segments'] == count:
                    row[metric['subset']] = metric['eer_percent'] if metric['status'] == 'ok' else 'N/A'
            matrix.append(row)
    temp = state / 'eer_matrix.csv.tmp'
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'segments'] + [d['subset'] for d in manifest['datasets']])
        writer.writeheader()
        writer.writerows(matrix)
    temp.replace(state / 'eer_matrix.csv')
    report = ['# EER по числу фрагментов аудио', '',
              'Модели 600M, 1B и 3B; 300M пропущена до появления весов. '
              '32 окна на запись, одинаковые позиции для всех моделей. '
              'Результат для N окон — среднее первых N сохранённых выходов модели. '
              'EER в процентах; `—` — ещё не завершено, `N/A` — один класс.', '',
              'Короткие записи сохраняют повторение аудио из исходного протокола; '
              'для одинаковых окон сохраняются одинаковые скоры и число уникальных окон. '
              'Фактические скоры каждого окна, начала окон и признаки fallback находятся в `MODEL/chunks/*.npz`.', '']
    for partition, title in [('test', 'Тестовые наборы'), ('reference_dev', 'Дополнительные dev-наборы')]:
        names = [d['subset'] for d in manifest['datasets'] if d['partition'] == partition]
        report += ['## ' + title, '', '| Модель | N | ' + ' | '.join(names) + ' |',
                   '|---|---:|' + '|'.join(['---:'] * len(names)) + '|']
        for row in matrix:
            values = [f"{row[name]:.4f}" if isinstance(row.get(name), (float, int)) else str(row.get(name, '—')) for name in names]
            report.append(f"| {row['model']} | {row['segments']} | " + ' | '.join(values) + ' |')
        report.append('')
    (state / 'results.md').write_text('\n'.join(report))


def load_audio_scores(model_output, audio_index=None, audio_path=None):
    model_output = Path(model_output)
    manifest = json.loads((model_output.parent / 'manifest.json').read_text())
    with sqlite3.connect(Path(manifest['audio_database']).as_uri() + '?mode=ro', uri=True) as db:
        if audio_index is None:
            row = db.execute('SELECT audio_index,audio_path FROM audios WHERE audio_path=?', (audio_path,)).fetchone()
        else:
            row = db.execute('SELECT audio_index,audio_path FROM audios WHERE audio_index=?', (audio_index,)).fetchone()
    if row is None:
        raise KeyError(audio_path if audio_index is None else audio_index)
    index, path = row
    chunk = index // manifest['chunk_size']
    with np.load(model_output / 'chunks' / f'{chunk:07d}.npz') as data:
        matches = np.flatnonzero(data['audio_indices'] == index)
        if len(matches) != 1:
            raise ValueError('Audio missing or duplicated in its score chunk')
        pos = matches[0]
        return {'audio_index': index, 'audio_path': path, 'scores': data['scores'][pos].copy(),
                'start_samples': data['start_samples'][pos].copy(),
                'audio_length': int(data['audio_lengths'][pos]),
                'unique_windows': int(data['unique_windows'][pos]), 'fallback': int(data['fallback'][pos])}
