# XLS-R 1B на исходных данных

Конфиг: `configs/model/w2v2x1b_2mlp_mlp_aasist.yaml`. Энкодер — `facebook/wav2vec2-xls-r-1b`, 48 transformer layers, hidden size 1280; существующий MLP/AASIST head. Используется последний hidden state без взвешенного объединения слоёв. SSL-энкодер обучается полностью. Для нового конфига включено non-reentrant gradient checkpointing; для других Wav2Vec2-конфигов поведение по умолчанию сохранено.

Запуск: `./scripts/start_xlsr1b_training.sh`. Tmux создаётся в Conda base, обучение выполняется в `antispoof3` через существующий `train/train.sh`. Веса предобучения сначала скачиваются один раз в `local/checkpoints/huggingface_xlsr1b/`; train processes используют этот кэш офлайн.

Имя tracking: `w2v2x1b_2mlp_mlp_aasist_original_data`. Значения `WANDB_RUN_NAME` и `MLOP_RUN` выставлены в `.env`; предыдущий `.env` сохранён приватно в `xlsr1b_20261010/.env.before`. Train/val CSV overrides очищены: используются исходные 52 train и 9 validation sources, доля train 100%, существующий профиль аугментаций. Исходные CSV не изменяются.

Параметры: 6 GPU, FSDP BF16, начальный batch size 32 на GPU, gradient accumulation 1, lr=1e-5, максимум 10 эпох. Валидация каждые 25000 train batches; дополнительных epoch-end проверок нет. Early stop после 50000 train batches без улучшения pooled validation EER. Сохраняется только лучший checkpoint.

Проверка:

```bash
tmux attach -t xlsr1b-training
cat model-experiments/xlsr1b_20261010/status.json
tail -f model-experiments/xlsr1b_20261010/training.log
```

Сохранённые параметры и revision предобучения — `xlsr1b_20261010/settings.json`. Выходы обучения — `outputs/w2v2x1b_2mlp_mlp_aasist_original_data/run_*/`, tracking — TensorBoard, как в текущем `.env`. Статус `running` означает, что train process запущен; журнал показывает фактический прогресс batches и возможные ошибки.

После ошибки runner не возобновляет обучение из checkpoint автоматически: запуск повторяет training с новым output run. Для осознанного resume используйте сохранённый checkpoint и штатную опцию `continue_from_checkpoint`; не запускайте вторую копию поверх активной tmux-сессии.

Продолжение после early stop (16 октября 2026): `bash scripts/start_xlsr1b_resume.sh`, сессия `xlsr1b-resume`, состояние и логи — `xlsr1b_resume_20261016/`. Исходный запуск остановился на шаге 150000; сохранился лучший checkpoint с шага 100000, pooled validation EER 1.817265%. Восстанавливаются веса, optimizer, scheduler и RNG всех шести ranks через `accelerator.load_state`. Продолжение выполняется с шага 100000, включая повторное прохождение последних 50000 шагов. Early stop отключён; batch остаётся 32 на GPU, валидация каждые 25000 шагов, предел — 10 эпох суммарно с учётом выполненных шагов. Оригинальные train/val и аугментации сохранены. Порядок выборки внутри прерванной эпохи не гарантирует точного побитового воспроизведения исходного запуска.

Tracking name сохранён; новые логи и лучшие checkpoints пишутся в отдельный `outputs/w2v2x1b_2mlp_mlp_aasist_original_data/run_2026-10-16_*/`. Исходный checkpoint и логи остаются в каталоге запуска от 10 октября. В новом каталоге сохраняются только улучшения относительно исходного EER; до первого улучшения лучшей моделью остаётся исходный checkpoint. Приватное окружение продолжения подготовлено отдельно; его повторная подготовка нужна при изменении параметров или credentials.

## XLS-R 2B: очередь на 5 эпох

17 октября 2026 подготовлен `configs/model/w2v2x2b_2mlp_mlp_aasist.yaml`: `facebook/wav2vec2-xls-r-2b`, hidden size 1920, 48 layers, тот же MLP/AASIST head и обработка аудио, что у нового XLS-R 1B. Исходный `w2v2x2b_mlp_kan_aasist.yaml` сохранён без изменений. Новый encoder использует non-reentrant gradient checkpointing и последний hidden state; waveform normalization и встроенный SpecAugment отключены, как в 1B.

Очередь: `bash scripts/start_xlsr2b_training.sh`; tmux-сессия `xlsr2b-training` создаётся в Conda base, runner работает в `antispoof3` и запускает штатный `train/train.sh`. Состояние, описание очереди и приватное окружение — `xlsr2b_20261017/`. Сначала веса предварительно скачиваются в `local/checkpoints/huggingface_xlsr2b/`; затем runner ждёт `state=complete` и `completed.json` от `xlsr1b_resume_20261016/`, а также освобождения всех шести GPU (менее 1024 MiB на каждой). При ошибке предшествующего запуска 2B автоматически не стартует; причина попадёт в `status.json`. Текущее обучение 1B не прерывается.

Параметры 2B: 5 эпох с нуля от pretrained 2B, исходные 52 train / 9 validation sources, 100% train, прежние аугментации, 6 GPU FSDP BF16, batch 32 на GPU, accumulation 1, lr=1e-5, validation каждые 25000 batches, early stop отключён. Сохраняется только лучший checkpoint по pooled validation EER. До освобождения GPU batch 32 не проверен реальным forward/backward на 2B; сборка Hydra-конфига проверена без запуска обучения.

Tracking name: `w2v2x2b_2mlp_mlp_aasist_original_data_5epochs`; `WANDB_RUN_NAME`, `MLOP_RUN` и `MAX_EPOCHS` в корневом `.env` будут выставлены при фактическом старте 2B. Во время ожидания параметры 1B в `.env` сохранены. Статус можно посмотреть в `xlsr2b_20261017/status.json`, лог очереди — `xlsr2b_20261017/runner.log`.

18 октября 2026 в 11:22 UTC 1B остановлен по запросу пользователя, до завершения лимита 10 эпох. Состояние — `stopped`; причина и лучший checkpoint записаны в `xlsr1b_resume_20261016/stopped.json`. Лучший результат продолжения: шаг 175000, pooled validation EER 1.812495%, `run_2026-10-16_10-24-23/checkpoints/step_175000.pt`. Checkpoint сохранён; состояние модели на момент принудительной остановки отдельно не сохранялось. Очередь дополнена поддержкой явно остановленного предшественника (`state=stopped` и `stopped.json`); GPU всё равно должны полностью освободиться. 2B начал запуск 18 октября в 11:22 UTC. Параметры в корневом `.env` переключены на tracking 2B и 5 эпох.

В 11:27 UTC проверены первые реальные обучающие шаги 2B: batch 32 на GPU помещается, loss и gradient norm конечные; GPU memory около 31 GiB на каждой карте. Подтверждение — `xlsr2b_20261017/startup_verification.json`. Последний записанный шаг остановленного 1B — 382823.

## Тестирование XLS-R 1B / 2B, 24 октября

`bash scripts/start_xlsr_evaluation.sh` запускает последовательную очередь в tmux `xlsr-test-evaluation`: лучшие XLS-R 1B (step 175000, validation EER 1.812495%) и XLS-R 2B (step 250000, validation EER 1.755310%). Оцениваются все исходные 26 CSV, 3367131 строки на модель: 18 test и 8 дополнительных dev-наборов. Используется `evaluation/eval.sh` через приватный launcher; исходные `eval.sh`, `evaluation.py`, аудиозагрузчик и модельный forward не изменены. Tmux создаётся в Conda base, вычисления выполняются в antispoof3 на 6 GPU, batch 48 на GPU, BF16 FSDP, исходный random crop/pad 64600 отсчётов, 16 kHz, mono и preemphasis; TTA/window slicing выключены.

Обёртка `evaluation/single_class_evaluation.py` отключает только расчёт EER/minDCF/CLLR для одного класса, позволяя исходному evaluator сохранить все logits. Все четыре таких набора оцениваются первыми: hds (4000 bonafide), elevenlabs_ours_test (309 spoof), openstt_plus_plus (61989 bonafide), syntetic_dysathria (2976 spoof). В JSON метрики одноклассовых наборов — null, в таблицах — N/A; сами скоры обязательны, а завершённость учитывается только после проверки количества строк, порядка путей, меток и конечности обоих score-столбцов.

Состояние и артефакты — `test_evaluation_20261024/`: `status.json`, `experiments.json`, `test_manifest.json`, `results.md`, `metrics.csv`, `eer_matrix.csv`; скоры в `01/scores/<subset>.csv` (1B) и `02/scores/<subset>.csv` (2B), колонки `audio_path,score_spoof,score_bonafide,label`. Логи — `01/evaluation.log` и `02/evaluation.log`. Для оценки создаются отдельные checkpoint views с symlink на исходные веса, поэтому предыдущие результаты не перезаписываются. Tracking names в `.env` переключаются перед каждой моделью; MLOP использует noop, скоры и метрики сохраняются локально. Сигнатуры фиксируют CSV, модельный конфиг и веса; повторный запуск проверяет ранее принятые CSV и продолжает незавершённые наборы.
