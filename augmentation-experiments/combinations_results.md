# Аугментации XLS-R 300M: семь новых комбинаций и сравнение 12 профилей

**Обновление 3 ноября:** запущено [тестирование всех семи моделей](test_evaluation_combinations_20261103/results.md) на всех 26 CSV, включая сохранение скоров одноклассовых наборов. [Статус очереди](test_evaluation_combinations_20261103/status.json). Числа ниже относятся к завершённому обучению и validation.

Все семь новых запусков завершились 2 ноября 2026 в 07:58 UTC по early stop. Общее время — 118 ч 06 мин. Лучший новый профиль: Всё без codec, pooled validation EER 2.0929%. Он ниже контроля без аугментаций на 0.4889 п. п., но выше прежнего codec-only (1.8904%) на 0.2025 п. п. Ни одна новая комбинация не превзошла codec-only по pooled validation EER.

[PDF](combinations_report/report.pdf) · [LaTeX](combinations_report/report.tex) · [CSV со всеми числами](combinations_report/data/summary.csv)

## Итоги новых комбинаций

| № | Профиль | Лучший val EER, % | Δ к codec-only, п. п. | Лучший шаг | Остановка | Время |
|---:|---|---:|---:|---:|---:|---|
| 06 | Codec + waveform | 3.2529 | +1.3625 | 75000 | 125000 | 11 ч 48 мин |
| 07 | Codec + RawBoost | 2.4174 | +0.5270 | 150000 | 200000 | 17 ч 51 мин |
| 08 | Codec + SpecAugment | 2.1550 | +0.2646 | 100000 | 150000 | 13 ч 23 мин |
| 09 | Всё без codec | 2.0929 | +0.2025 | 200000 | 250000 | 22 ч 55 мин |
| 10 | Всё без RawBoost | 2.4961 | +0.6057 | 175000 | 225000 | 21 ч 35 мин |
| 11 | Всё без SpecAugment | 2.1055 | +0.2151 | 150000 | 200000 | 19 ч 18 мин |
| 12 | Всё без waveform | 2.6391 | +0.7487 | 75000 | 125000 | 11 ч 16 мин |

## Сравнение всех 12 профилей

| № | Профиль | C | W | R | S | Лучший val EER, % | Δ к контролю, п. п. |
|---:|---|:---:|:---:|:---:|:---:|---:|---:|
| 01 | Без аугментаций | — | — | — | — | 2.5818 | +0.0000 |
| 02 | Codec | ✓ | — | — | — | 1.8904 | -0.6914 |
| 03 | Waveform | — | ✓ | — | — | 2.7720 | +0.1903 |
| 04 | RawBoost | — | — | ✓ | — | 2.4116 | -0.1702 |
| 05 | SpecAugment | — | — | — | ✓ | 2.4647 | -0.1171 |
| 06 | Codec + waveform | ✓ | ✓ | — | — | 3.2529 | +0.6711 |
| 07 | Codec + RawBoost | ✓ | — | ✓ | — | 2.4174 | -0.1644 |
| 08 | Codec + SpecAugment | ✓ | — | — | ✓ | 2.1550 | -0.4268 |
| 09 | Всё без codec | — | ✓ | ✓ | ✓ | 2.0929 | -0.4889 |
| 10 | Всё без RawBoost | ✓ | ✓ | — | ✓ | 2.4961 | -0.0857 |
| 11 | Всё без SpecAugment | ✓ | ✓ | ✓ | — | 2.1055 | -0.4763 |
| 12 | Всё без waveform | ✓ | — | ✓ | ✓ | 2.6391 | +0.0574 |

C = codec, W = waveform, R = RawBoost, S = SSL feature masking.

Codec + SpecAugment улучшает ASVspoof5 dev относительно codec-only (0.4371 против 0.5171%) и ASVspoof2021 LA (3.5986 против 4.2931%), но ухудшает DF (3.3382 против 2.1753%). Это объясняет, почему локальные улучшения не дают лучшего pooled EER. Разница между двумя лучшими новыми профилями (всё без codec и всё без SpecAugment) всего 0.0126 п. п.; одного запуска недостаточно для вывода об устойчивом преимуществе. Полного профиля C+W+R+S в этой серии нет, поэтому leave-one-out варианты не сравниваются с полной комбинацией.

![Сравнение validation EER](combinations_report/figures/validation_comparison.png)

## EER по каждому validation-набору

Значения взяты на шаге лучшего **общего** EER каждого запуска; это не независимые минимумы по столбцам.

| № / профиль | cdadd_dev | asvspoof5_dev | asvspoof2021_df | asvspoof2021_la | asvspoof2019_dev | add2022_dev | add2023_12_dev | emofake_dev | librivoc_dev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 Без аугментаций | 0.0392 | 1.0245 | 3.1793 | 4.3614 | 0.0443 | 0.2607 | 0.2607 | 0.0000 | 0.0379 |
| 02 Codec | 0.0293 | 0.5171 | 2.1753 | 4.2931 | 0.1570 | 0.2237 | 0.2160 | 0.0000 | 0.1610 |
| 03 Waveform | 0.0066 | 1.2956 | 2.9405 | 6.4004 | 0.7008 | 0.1789 | 0.3035 | 0.0321 | 0.1136 |
| 04 RawBoost | 0.0066 | 0.8997 | 2.7015 | 4.5091 | 0.4311 | 0.6071 | 0.6480 | 0.0000 | 0.0473 |
| 05 SpecAugment | 0.0293 | 0.5235 | 3.0412 | 5.1923 | 0.0774 | 0.3035 | 0.3035 | 0.0000 | 0.0095 |
| 06 Codec + waveform | 0.0619 | 0.9095 | 4.2446 | 7.2197 | 2.0010 | 0.2607 | 0.2530 | 0.0321 | 0.0821 |
| 07 Codec + RawBoost | 0.0033 | 1.0147 | 2.9093 | 5.9180 | 0.4003 | 0.0875 | 0.0952 | 0.0000 | 0.1515 |
| 08 Codec + SpecAugment | 0.0359 | 0.4371 | 3.3382 | 3.5986 | 0.2742 | 0.3463 | 0.3367 | 0.0554 | 0.1420 |
| 09 Всё без codec | 0.0000 | 0.9095 | 2.1622 | 5.0185 | 0.2674 | 0.0837 | 0.0875 | 0.0000 | 0.0063 |
| 10 Всё без RawBoost | 0.0000 | 1.1360 | 2.2063 | 6.8339 | 0.5881 | 0.3892 | 0.3892 | 0.0000 | 0.1136 |
| 11 Всё без SpecAugment | 0.0066 | 1.1360 | 2.6352 | 3.8814 | 0.3050 | 0.1304 | 0.1304 | 0.0000 | 0.0000 |
| 12 Всё без waveform | 0.0652 | 0.5776 | 3.7759 | 5.2457 | 0.8247 | 0.1732 | 0.1732 | 0.0321 | 0.2241 |

## Кривые и протокол

XLS-R 300M с прежним MLP/AASIST head, исходные 52 train / 9 validation sources, batch 32 на GPU × 6 GPU, BF16 FSDP, accumulation 1, lr=1e-5. Максимум 10 эпох; validation каждые 25000 batches; patience 50000 без улучшения. Выбирается один checkpoint по EER объединённых validation-предсказаний, а не среднему девяти EER. Codec p=0.6 на augmented-ветке, вероятность original audio 0.7; waveform и RawBoost p=0.2, RawBoost algorithm 5. SpecAugment — training-only time/channel masking SSL features, p=0.2, max fraction 0.1.

![Validation curves](combinations_report/figures/validation_curves.png)

![Training loss](combinations_report/figures/training_loss.png)

![Validation per dataset](combinations_report/figures/validation_per_dataset.png)

## Ошибки и ограничения

Новые профили используют opt-in safe_audio_shapes: исправлены размерность mono перед Compose и целочисленная частота при speed perturbation. В старых waveform/RawBoost запусках были NoneType-пропуски; поэтому сравнение серий не является контролируемым изменением только набора аугментаций. В новых запусках сохраняются другие сообщения о пропуске: короткие/пустые аудио, ошибки преобразований и нечитаемые файлы. Число сообщений не равно числу уникальных потерянных аудио: dataset пробует следующий пример взамен ошибочного. Для аудита нужен отдельный разбор исходных файлов и повторные запуски. По одному запуску на профиль; статистическая значимость различий не установлена. В контроле 01 validation проводилась каждые 1000 шагов и в конце эпохи, в остальных — каждые 25000.

Для контроля 01 монитор записал запрос остановки на шаге 216052; в TensorBoard сохранилось 216119 train/loss events. В CSV эти величины разделены как reported_stop_step и logged_batches; это задержка наблюдения/остановки, а не дополнительная валидация. Для новых семи запусков счётчики и early-stop шаги совпадают.

| № | Сообщения о пропуске | На 1000 номинальных train-примеров | NoneType | NaN/Inf в train-метриках |
|---:|---:|---:|---:|---:|
| 6 | 3544 | 0.1477 | 0 | 0 |
| 7 | 4685 | 0.1220 | 0 | 0 |
| 8 | 301 | 0.0105 | 0 | 0 |
| 9 | 1116 | 0.0232 | 0 | 0 |
| 10 | 6477 | 0.1499 | 0 | 0 |
| 11 | 5794 | 0.1509 | 0 | 0 |
| 12 | 3029 | 0.1262 | 0 | 0 |

Знаменатель — batches × 32 × 6; это частота сообщений относительно номинального объёма, не доля уникальных потерянных аудио.

![Длительность и сообщения об ошибках](combinations_report/figures/duration_and_errors.png)

## Тестирование

Тестовая оценка новых комбинаций 06–12 ещё не проводилась. Все EER этого отчёта — validation. Для старых профилей 01–05 отдельные тестовые результаты сохранены в augmentation-experiments/test_evaluation/results.md. Отчёт от 10 октября остаётся историческим и эти новые комбинации не включает.

## Артефакты

| № | Лучший checkpoint |
|---:|---|
| 6 | [step_75000.pt](../outputs/augmentation_w2v2x300m_06_codec_waveform/run_2026-10-28_09-53-22/checkpoints/step_75000.pt) |
| 7 | [step_150000.pt](../outputs/augmentation_w2v2x300m_07_codec_rawboost/run_2026-10-28_21-41-31/checkpoints/step_150000.pt) |
| 8 | [step_100000.pt](../outputs/augmentation_w2v2x300m_08_codec_specaugment/run_2026-10-29_15-32-56/checkpoints/step_100000.pt) |
| 9 | [step_200000.pt](../outputs/augmentation_w2v2x300m_09_all_without_codec/run_2026-10-30_04-55-35/checkpoints/step_200000.pt) |
| 10 | [step_175000.pt](../outputs/augmentation_w2v2x300m_10_all_without_rawboost/run_2026-10-31_03-50-45/checkpoints/step_175000.pt) |
| 11 | [step_150000.pt](../outputs/augmentation_w2v2x300m_11_all_without_specaugment/run_2026-11-01_01-25-22/checkpoints/step_150000.pt) |
| 12 | [step_75000.pt](../outputs/augmentation_w2v2x300m_12_all_without_waveform/run_2026-11-01_20-42-54/checkpoints/step_75000.pt) |

Исходники: `runs/combinations_20261028/*.completed.json`, `checkpoints/best.json`, TensorBoard events и train logs. У исходных scalars step=0, поэтому ось шагов восстановлена по числу train/loss events. Проверки совпадения лучшего EER, early stop и checkpoint retention — в `combinations_report/data/verification.json`. Пересборка: `python3 scripts/report_augmentation_combinations.py` из корня проекта.
