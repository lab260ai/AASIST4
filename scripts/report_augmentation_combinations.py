#!/usr/bin/env python3
"""Rebuild the augmentation report from saved checkpoints, events and logs."""
from array import array
import argparse
from collections import Counter
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.compat.proto import event_pb2

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'augmentation-experiments'
STATE = BASE / 'runs/combinations_20261028'
OUT = BASE / 'combinations_report'
LABELS = {
    1: 'Без аугментаций', 2: 'Codec', 3: 'Waveform', 4: 'RawBoost', 5: 'SpecAugment',
    6: 'Codec + waveform', 7: 'Codec + RawBoost', 8: 'Codec + SpecAugment',
    9: 'Всё без codec', 10: 'Всё без RawBoost', 11: 'Всё без SpecAugment', 12: 'Всё без waveform',
}
DATASETS = ['cdadd_dev', 'asvspoof5_dev', 'asvspoof2021_df', 'asvspoof2021_la',
            'asvspoof2019_dev', 'add2022_dev', 'add2023_12_dev', 'emofake_dev', 'librivoc_dev']


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def duration(hours):
    minutes = round(hours * 60)
    return f'{minutes // 60} ч {minutes % 60:02d} мин'


def events(run):
    for path in sorted((run / 'logs').rglob('events.out.tfevents.*')):
        with path.open('rb') as f:
            while True:
                head = f.read(12)
                if len(head) != 12:break
                size = struct.unpack('<Q', head[:8])[0]; body = f.read(size); crc = f.read(4)
                if len(body) != size or len(crc) != 4:break
                event = event_pb2.Event.FromString(body)
                for value in event.summary.value:
                    if value.HasField('simple_value'):
                        yield event.wall_time, value.tag, float(value.simple_value)


def extract():
    runs, sources = [], []
    for number in range(1, 13):
        state = STATE if number >= 6 else BASE / 'runs/sequence_20260925'
        completed_path = state / f'{number:02d}.completed.json'
        completed = json.loads(completed_path.read_text())
        if number >= 6:
            run = Path(completed['output_directory']); log = Path(completed['log'])
            started = completed['started_at']; job = completed['job']
        else:
            candidates = list((ROOT / 'outputs' / completed['run_name']).glob('*/checkpoints/best.json'))
            assert len(candidates) == 1
            run = candidates[0].parent.parent; log = state / f'{number:02d}.log'
            started = dt.datetime.strptime(run.name, 'run_%Y-%m-%d_%H-%M-%S').replace(tzinfo=dt.timezone.utc).timestamp()
            job = {'codec': number == 2, 'waveform': number == 3,
                   'rawboost': number == 4, 'specaugment': number == 5}
        metadata_path = run / 'checkpoints/best.json'; best = json.loads(metadata_path.read_text())
        assert (metadata_path.parent / best['checkpoint'] / 'pytorch_model_fsdp.bin').is_file()
        if number >= 6:assert best == completed['best']
        count = 0; nonfinite = 0; bins = []; validations = []; loss_sum = 0.; bin_count = 0
        for wall, tag, value in events(run):
            if tag in ('train/loss', 'train/grad_norm', 'lr'):nonfinite += not math.isfinite(value)
            if tag == 'train/loss':
                count += 1; loss_sum += value; bin_count += 1
                if bin_count == 1000:
                    bins.append({'step': count, 'mean_loss': loss_sum / bin_count})
                    loss_sum = 0.; bin_count = 0
            elif tag.startswith('train_epoch/') and tag.endswith('/eer'):
                validations.append({'step': count, 'tag': tag, 'value': value, 'wall_time': wall})
        if bin_count:bins.append({'step': count, 'mean_loss': loss_sum / bin_count})
        pooled = [x for x in validations if x['tag'] == 'train_epoch/all_datasets/eer']
        selected = [x for x in pooled if x['step'] == best['step']]
        assert selected and abs(selected[-1]['value'] - best['overall_eer']) < 1e-5, (number, best, pooled)
        assert abs(min(x['value'] for x in pooled) - best['overall_eer']) < 1e-5
        per_dataset = {}
        for name in DATASETS:
            points = [x for x in validations if x['step'] == best['step'] and x['tag'] == f'train_epoch/{name}/eer']
            assert points, (number, name)
            per_dataset[name] = points[-1]['value']
        errors = Counter(); none_count = 0; stop = None
        if log.exists():
            with log.open(errors='replace') as f:
                for line in f:
                    none_count += "'NoneType' object has no attribute 'ndim'" in line
                    match = re.search(r'Early stopping at step (\d+)', line)
                    if match:stop = int(match[1])
                    marker = 'Error applying augmentations to audio file '
                    if marker in line:
                        error = line.split(marker, 1)[1].partition(': ')[2].split('. Skipping sample.', 1)[0].strip()
                        error = re.sub(r'/[^\s\x27\x22]+', '<path>', error)
                        errors[re.sub(r'\d+', 'N', error)] += 1
        if number >= 6:
            assert stop == best['step'] + 50000 and count == stop, (number, stop, count)
            assert len(list((run / 'checkpoints').glob('step_*.pt'))) == 1
        result = {'number': number, 'label': LABELS[number], 'run': str(run), 'job': job,
                  'best_step': best['step'], 'best_eer': best['overall_eer'], 'stop_step': stop or count,
                  'logged_batches': count, 'validation_count': len(pooled), 'last_eer': pooled[-1]['value'],
                  'hours': (completed['completed_at'] - started) / 3600,
                  'started_at': started, 'completed_at': completed['completed_at'],
                  'checkpoint': str(metadata_path.parent / best['checkpoint']), 'nonfinite_metrics': nonfinite,
                  'none_type_errors': none_count, 'skip_messages': sum(errors.values()),
                  'errors': dict(errors), 'per_dataset': per_dataset, 'pooled': pooled, 'loss_bins': bins}
        runs.append(result)
        for source in (completed_path, metadata_path):
            sources.append({'path': str(source.relative_to(ROOT)), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
        print(f'{number:02d}: best={best["overall_eer"]:.6f}, batches={count}, validation={len(pooled)}, skips={sum(errors.values())}', flush=True)
    return runs, sources


def figure(name):
    plt.tight_layout()
    for extension in ('png', 'pdf'):plt.savefig(OUT / 'figures' / f'{name}.{extension}', dpi=160, bbox_inches='tight')
    plt.close()


def plots(runs):
    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.2})
    ordered = sorted(runs, key=lambda r: r['best_eer'])
    plt.figure(figsize=(9, 6))
    plt.barh([f"{r['number']:02d} {r['label']}" for r in ordered], [r['best_eer'] for r in ordered],
             color=['#d68a22' if r['number'] <= 5 else '#327da8' for r in ordered])
    plt.gca().invert_yaxis(); plt.xlabel('Лучший pooled validation EER, % (меньше — лучше)')
    for i, r in enumerate(ordered):plt.text(r['best_eer'] + .02, i, f"{r['best_eer']:.4f}", va='center', fontsize=9)
    plt.xlim(0, 3.7); figure('validation_comparison')
    plt.figure(figsize=(10, 5))
    for r in runs[5:]:plt.plot([p['step'] / 1000 for p in r['pooled']], [p['value'] for p in r['pooled']], '.-', label=f"{r['number']:02d} {r['label']}")
    plt.axhline(runs[1]['best_eer'], color='black', ls='--', label='02 codec-only best')
    plt.xlabel('Train batches, тыс.'); plt.ylabel('Pooled validation EER, %'); plt.legend(fontsize=8, ncol=2); figure('validation_curves')
    plt.figure(figsize=(10, 5))
    for r in runs[5:]:plt.plot([p['step'] / 1000 for p in r['loss_bins']], [p['mean_loss'] for p in r['loss_bins']], label=f"{r['number']:02d} {r['label']}")
    plt.yscale('log'); plt.xlabel('Train batches, тыс.'); plt.ylabel('Train loss, среднее по 1000 batches'); plt.legend(fontsize=8, ncol=2); figure('training_loss')
    values = np.array([[r['per_dataset'][name] for name in DATASETS] for r in runs])
    fig, ax = plt.subplots(figsize=(13, 7)); mesh = ax.imshow(values, cmap='YlOrRd', aspect='auto', vmin=0, vmax=7)
    ax.set_xticks(range(9), DATASETS, rotation=35, ha='right', fontsize=8)
    ax.set_yticks(range(12), [f"{r['number']:02d} {r['label']}" for r in runs]); ax.grid(False)
    for i in range(12):
        for j in range(9):ax.text(j, i, f'{values[i,j]:.3f}', ha='center', va='center', fontsize=8, color='white' if values[i,j] > 4 else 'black')
    fig.colorbar(mesh, ax=ax, label='Validation EER, %'); figure('validation_per_dataset')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar([str(r['number']) for r in runs[5:]], [r['hours'] for r in runs[5:]])
    axes[0].set(xlabel='Эксперимент', ylabel='Часы обучения с валидацией')
    axes[1].bar([str(r['number']) for r in runs[5:]], [r['skip_messages'] for r in runs[5:]], color='#be7144')
    axes[1].set(xlabel='Эксперимент', ylabel='Сообщения о пропущенных примерах'); figure('duration_and_errors')


def latex_escape(text):
    return str(text).replace('\\', '\\textbackslash{}').replace('_', '\\_').replace('%', '\\%').replace('&', '\\&').replace('#', '\\#')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--use-cache', action='store_true', help='Reuse extracted values after verifying metadata hashes')
    options = parser.parse_args()
    for sub in ('data', 'figures', 'fonts'):(OUT / sub).mkdir(parents=True, exist_ok=True)
    if options.use_cache:
        runs = json.loads((OUT / 'data/analysis.json').read_text())
        sources = json.loads((OUT / 'data/source_manifest.json').read_text())
        for source in sources:
            assert hashlib.sha256((ROOT / source['path']).read_bytes()).hexdigest() == source['sha256']
    else:
        runs, sources = extract()
    # The legacy monitor's stop request preceded the last flushed loss events.
    runs[0]['reported_stop_step'] = json.loads((BASE / 'runs/sequence_20260925/01.completed.json').read_text())['stopped_step']
    plots(runs)
    control = runs[0]['best_eer']; codec = runs[1]['best_eer']; new = runs[5:]
    total = sum(r['hours'] for r in new); best = min(new, key=lambda r: r['best_eer'])
    summary = [{'number': r['number'], 'profile': r['label'], 'codec': r['job']['codec'],
                'waveform': r['job']['waveform'], 'rawboost': r['job']['rawboost'], 'specaugment': r['job']['specaugment'],
                'best_eer_percent': r['best_eer'], 'delta_vs_no_augmentation_pp': r['best_eer'] - control,
                'delta_vs_codec_only_pp': r['best_eer'] - codec, 'best_step': r['best_step'],
                'stop_step': r['stop_step'], 'reported_stop_step': r.get('reported_stop_step', r['stop_step']),
                'logged_batches': r['logged_batches'], 'validation_count': r['validation_count'], 'hours': r['hours'],
                'skip_messages': r['skip_messages'], 'none_type_errors': r['none_type_errors'],
                'nonfinite_metrics': r['nonfinite_metrics'], 'checkpoint': r['checkpoint']} for r in runs]
    csv_write(OUT / 'data/summary.csv', summary)
    csv_write(OUT / 'data/validation_per_dataset.csv', [{'number': r['number'], 'profile': r['label'], **r['per_dataset']} for r in runs])
    csv_write(OUT / 'data/validation_curves.csv', [{'number': r['number'], **p} for r in runs for p in r['pooled']])
    csv_write(OUT / 'data/training_loss_1000_batches.csv', [{'number': r['number'], **p} for r in runs for p in r['loss_bins']])
    (OUT / 'data/analysis.json').write_text(json.dumps(runs, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (OUT / 'data/source_manifest.json').write_text(json.dumps(sources, indent=2) + '\n')
    verification = {'runs': len(runs), 'completed_new_runs': 7, 'all_best_eer_match_events': True,
                    'all_new_runs_stopped_at_best_plus_50000': True, 'all_new_runs_keep_one_checkpoint': True,
                    'new_nonfinite_training_metrics': sum(r['nonfinite_metrics'] for r in new),
                    'new_none_type_errors': sum(r['none_type_errors'] for r in new)}
    (OUT / 'data/verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    lead = (f'Все семь новых запусков завершились 2 ноября 2026 в 07:58 UTC по early stop. '
            f'Общее время — {duration(total)}. Лучший новый профиль: {best["label"]}, '
            f'pooled validation EER {best["best_eer"]:.4f}%. '
            f'Он ниже контроля без аугментаций на {control-best["best_eer"]:.4f} п. п., '
            f'но выше прежнего codec-only ({codec:.4f}%) на {best["best_eer"]-codec:.4f} п. п. '
            'Ни одна новая комбинация не превзошла codec-only по pooled validation EER.')
    protocol = ('XLS-R 300M с прежним MLP/AASIST head, исходные 52 train / 9 validation sources, '
                'batch 32 на GPU × 6 GPU, BF16 FSDP, accumulation 1, lr=1e-5. '
                'Максимум 10 эпох; validation каждые 25000 batches; patience 50000 без улучшения. '
                'Выбирается один checkpoint по EER объединённых validation-предсказаний, а не среднему девяти EER. '
                'Codec p=0.6 на augmented-ветке, вероятность original audio 0.7; waveform и RawBoost p=0.2, '
                'RawBoost algorithm 5. SpecAugment — training-only time/channel masking SSL features, p=0.2, max fraction 0.1.')
    caveats = ('Новые профили используют opt-in safe_audio_shapes: исправлены размерность mono перед Compose '
               'и целочисленная частота при speed perturbation. В старых waveform/RawBoost запусках были NoneType-пропуски; '
               'поэтому сравнение серий не является контролируемым изменением только набора аугментаций. '
               'В новых запусках сохраняются другие сообщения о пропуске: короткие/пустые аудио, ошибки преобразований '
               'и нечитаемые файлы. Число сообщений не равно числу уникальных потерянных аудио: dataset пробует следующий '
               'пример взамен ошибочного. Для аудита нужен отдельный разбор исходных файлов и повторные запуски. '
               'По одному запуску на профиль; статистическая значимость различий не установлена. '
               'В контроле 01 validation проводилась каждые 1000 шагов и в конце эпохи, в остальных — каждые 25000.')
    testing = ('Тестовая оценка новых комбинаций 06–12 ещё не проводилась. Все EER этого отчёта — validation. '
               'Для старых профилей 01–05 отдельные тестовые результаты сохранены в augmentation-experiments/test_evaluation/results.md. '
               'Отчёт от 10 октября остаётся историческим и эти новые комбинации не включает.')
    observations = ('Codec + SpecAugment улучшает ASVspoof5 dev относительно codec-only '
                    '(0.4371 против 0.5171%) и ASVspoof2021 LA (3.5986 против 4.2931%), '
                    'но ухудшает DF (3.3382 против 2.1753%). Это объясняет, почему локальные улучшения '
                    'не дают лучшего pooled EER. Разница между двумя лучшими новыми профилями '
                    '(всё без codec и всё без SpecAugment) всего 0.0126 п. п.; одного запуска '
                    'недостаточно для вывода об устойчивом преимуществе. Полного профиля C+W+R+S '
                    'в этой серии нет, поэтому leave-one-out варианты не сравниваются с полной комбинацией.')
    legacy_note = ('Для контроля 01 монитор записал запрос остановки на шаге 216052; '
                   'в TensorBoard сохранилось 216119 train/loss events. В CSV эти величины '
                   'разделены как reported_stop_step и logged_batches; это задержка наблюдения/остановки, '
                   'а не дополнительная валидация. Для новых семи запусков счётчики и early-stop шаги совпадают.')
    lines = ['# Аугментации XLS-R 300M: семь новых комбинаций и сравнение 12 профилей', '', lead, '',
             '[PDF](combinations_report/report.pdf) · [LaTeX](combinations_report/report.tex) · '
             '[CSV со всеми числами](combinations_report/data/summary.csv)', '', '## Итоги новых комбинаций', '',
             '| № | Профиль | Лучший val EER, % | Δ к codec-only, п. п. | Лучший шаг | Остановка | Время |',
             '|---:|---|---:|---:|---:|---:|---|']
    for r in new:lines.append(f"| {r['number']:02d} | {r['label']} | {r['best_eer']:.4f} | {r['best_eer']-codec:+.4f} | {r['best_step']} | {r['stop_step']} | {duration(r['hours'])} |")
    lines += ['', '## Сравнение всех 12 профилей', '',
              '| № | Профиль | C | W | R | S | Лучший val EER, % | Δ к контролю, п. п. |',
              '|---:|---|:---:|:---:|:---:|:---:|---:|---:|']
    for r in runs:
        flags = ['✓' if r['job'][key] else '—' for key in ('codec', 'waveform', 'rawboost', 'specaugment')]
        lines.append(f"| {r['number']:02d} | {r['label']} | " + ' | '.join(flags) + f" | {r['best_eer']:.4f} | {r['best_eer']-control:+.4f} |")
    lines += ['', 'C = codec, W = waveform, R = RawBoost, S = SSL feature masking.', '', observations, '',
              '![Сравнение validation EER](combinations_report/figures/validation_comparison.png)', '',
              '## EER по каждому validation-набору', '',
              'Значения взяты на шаге лучшего **общего** EER каждого запуска; это не независимые минимумы по столбцам.', '',
              '| № / профиль | ' + ' | '.join(DATASETS) + ' |', '|---|' + '|'.join(['---:'] * len(DATASETS)) + '|']
    for r in runs:lines.append(f"| {r['number']:02d} {r['label']} | " + ' | '.join(f"{r['per_dataset'][key]:.4f}" for key in DATASETS) + ' |')
    lines += ['', '## Кривые и протокол', '', protocol, '',
              '![Validation curves](combinations_report/figures/validation_curves.png)', '',
              '![Training loss](combinations_report/figures/training_loss.png)', '',
              '![Validation per dataset](combinations_report/figures/validation_per_dataset.png)', '',
              '## Ошибки и ограничения', '', caveats, '', legacy_note, '',
              '| № | Сообщения о пропуске | На 1000 номинальных train-примеров | NoneType | NaN/Inf в train-метриках |',
              '|---:|---:|---:|---:|---:|']
    for r in new:lines.append(f"| {r['number']} | {r['skip_messages']} | {r['skip_messages']/(r['logged_batches']*192)*1000:.4f} | {r['none_type_errors']} | {r['nonfinite_metrics']} |")
    lines += ['', 'Знаменатель — batches × 32 × 6; это частота сообщений относительно номинального объёма, не доля уникальных потерянных аудио.', '',
              '![Длительность и сообщения об ошибках](combinations_report/figures/duration_and_errors.png)', '', '## Тестирование', '', testing, '',
              '## Артефакты', '', '| № | Лучший checkpoint |', '|---:|---|']
    for r in new:
        relative = Path(r['checkpoint']).relative_to(ROOT)
        lines.append(f"| {r['number']} | [{Path(r['checkpoint']).name}](../{relative}) |")
    lines += ['', 'Исходники: `runs/combinations_20261028/*.completed.json`, `checkpoints/best.json`, TensorBoard events и train logs. '
              'У исходных scalars step=0, поэтому ось шагов восстановлена по числу train/loss events. '
              'Проверки совпадения лучшего EER, early stop и checkpoint retention — в `combinations_report/data/verification.json`. '
              'Пересборка: `python3 scripts/report_augmentation_combinations.py` из корня проекта.', '']
    (BASE / 'combinations_results.md').write_text('\n'.join(lines))
    fonts = ROOT / 'reports/2026-10-10/fonts'
    for file in fonts.glob('*.ttf'):shutil.copy2(file, OUT / 'fonts' / file.name)
    tex = [r'\documentclass[10pt,a4paper]{article}', r'\usepackage[margin=18mm]{geometry}',
           r'\usepackage{fontspec}', r'\setmainfont[Path=fonts/,BoldFont=DejaVuSans-Bold.ttf]{DejaVuSans.ttf}',
           r'\usepackage{polyglossia}\setdefaultlanguage{russian}', r'\usepackage{graphicx,booktabs,longtable,pdflscape,array}',
           r'\usepackage[unicode,colorlinks=true,urlcolor=blue]{hyperref}',
           r'\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}\setlength{\emergencystretch}{3em}',
           r'\title{Аугментации XLS-R 300M: результаты 12 профилей}', r'\date{3 ноября 2026}',
           r'\begin{document}\maketitle', latex_escape(lead), r'\section{Новые комбинации}',
           r'\small\begin{longtable}{rlrrrrl}\toprule № & Профиль & EER, \% & Best step & Stop step & Val checks & Время\\\midrule']
    for r in new:tex.append(f"{r['number']} & {latex_escape(r['label'])} & {r['best_eer']:.4f} & {r['best_step']} & {r['stop_step']} & {r['validation_count']} & {duration(r['hours'])}\\\\")
    tex += [r'\bottomrule\end{longtable}\normalsize', r'\section{Сравнение с предыдущей серией}',
            r'\begin{center}\includegraphics[width=\textwidth]{figures/validation_comparison.pdf}\end{center}', latex_escape(observations), latex_escape(protocol),
            r'\section{Кривые новых запусков}', r'\includegraphics[width=\textwidth]{figures/validation_curves.pdf}',
            r'\includegraphics[width=\textwidth]{figures/training_loss.pdf}',
            r'\clearpage\begin{landscape}\section{Validation EER по наборам}',
            'Выбран один checkpoint по pooled validation EER для каждой строки. Столбцы: CD-ADD, ASV5, ASV21 DF, ASV21 LA, ASV19, ADD22, ADD23, EmoFake, LibriVoc.',
            r'\small\begin{longtable}{rlrrrrrrrrr}\toprule № & Профиль & CD-ADD & ASV5 & DF & LA & ASV19 & ADD22 & ADD23 & Emo & Libri\\\midrule']
    for r in runs:tex.append(f"{r['number']} & {latex_escape(r['label'])} & " + ' & '.join(f"{r['per_dataset'][key]:.4f}" for key in DATASETS) + r'\\')
    tex += [r'\bottomrule\end{longtable}\normalsize', r'\includegraphics[width=.96\linewidth,height=.65\textheight,keepaspectratio]{figures/validation_per_dataset.pdf}',
            r'\end{landscape}', r'\section{Надёжность и ограничения}', latex_escape(caveats), latex_escape(legacy_note),
            r'\small\begin{longtable}{rrrrr}\toprule № & Пропуски (сообщения) & На 1000 train-примеров & NoneType & NaN/Inf\\\midrule']
    for r in new:tex.append(f"{r['number']} & {r['skip_messages']} & {r['skip_messages']/(r['logged_batches']*192)*1000:.4f} & {r['none_type_errors']} & {r['nonfinite_metrics']}\\\\")
    tex += [r'\bottomrule\end{longtable}\normalsize', r'\includegraphics[width=\textwidth]{figures/duration_and_errors.pdf}',
            r'\section{Тестовая оценка и воспроизводимость}', latex_escape(testing),
            'Численные таблицы, исходные истории валидации, train loss с усреднением по 1000 batches, '
            'проверки и fingerprints метаданных приложены в каталоге data. '
            'Соответствие лучшего EER проверено по TensorBoard для всех 12 моделей; '
            'все 7 новых запусков остановились на best step + 50000 и сохранили по одному checkpoint. '
            'Приватные env-файлы и веса не включены в отчёт.', r'\end{document}']
    (OUT / 'report.tex').write_text('\n'.join(tex) + '\n')
    print(json.dumps({'new_series_hours': total, 'best_new_eer': best['best_eer'], **verification}, indent=2))


if __name__ == '__main__':main()
