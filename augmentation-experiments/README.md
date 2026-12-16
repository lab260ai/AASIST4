# W2V2 XLS-R 300M augmentation experiments

This sequence trains `w2v2x300m_2mlp_mlp_aasist` for at most 10 epochs on the original configured data: 52 training datasets (17,126,196 metadata rows) and 9 validation datasets. The earlier `TRAIN_SINGLE_CSV` and `VAL_CSV_DIR` overrides are cleared only in private per-run environment files. The repository `.env` now defaults to validation every 25,000 steps, without extra epoch-end validation, and early stopping after 50,000 steps for subsequent runs; the already-running first process retains its original 1,000-step interval and uses the separate early-stop monitor.

| Order | Run name | Validation interval | Codec | Waveform | RawBoost | SSL feature masking |
|---:|---|---:|:---:|:---:|:---:|:---:|
| 1 | `augmentation_w2v2x300m_01_no_augmentations` | 1,000 | off | off | off | off |
| 2 | `augmentation_w2v2x300m_02_codec_only` | 25,000 | on | off | off | off |
| 3 | `augmentation_w2v2x300m_03_waveform_only` | 25,000 | off | on | off | off |
| 4 | `augmentation_w2v2x300m_04_rawboost_only` | 25,000 | off | off | on | off |
| 5 | `augmentation_w2v2x300m_05_spectrogram_only` | 25,000 | off | off | off | on |

The model consumes waveforms and has no spectrogram input. The fifth profile therefore applies SpecAugment-style contiguous time and feature-channel masks to the Wav2Vec2 hidden representation before the MLP bridge. It is active only in training mode.

The codec profile uses the existing codec probability (`0.6`). The configured `use_orig_audio_prob=0.7` is preserved, so codec and waveform/RawBoost processing is attempted on the augmented branch (30% of sampled items). Enabled waveform transforms each use `p=0.2`; RawBoost uses `p=0.2`, algorithm 5. Feature masking independently enables time and channel masks with probability `0.2` and masks up to 10% of the respective axis.

Each run gets private `WANDB_RUN_NAME` and `MLOP_RUN` values. With the current `LOG_WITH=tensorboard`, tracking is written under the configured TensorBoard log directory and the run name also determines its `outputs/<run-name>/...` directory. Only the checkpoint with the lowest aggregate validation EER is retained for each run.

Monitor the sequence with:

```bash
tmux attach -t augmentation-experiments
cat augmentation-experiments/runs/sequence_20260925/status.json
tail -f augmentation-experiments/runs/sequence_20260925/01.log
```

The runner stops on a failed experiment and skips experiments that already have a completion marker when restarted.

Early stopping is enabled for this sequence: training ends after a completed validation when the aggregate validation EER has not strictly improved for 50,000 training batches. A new best checkpoint resets the counter. The 10-epoch limit remains the maximum. The best checkpoint is retained, and a normal early stop advances the runner to the next profile. The first process was launched before this trainer option existed; `scripts/watch_running_augmentation_early_stop.py` monitors its TensorBoard metrics and checkpoint metadata, then hands the sequence to the updated runner at the same threshold. Its live state is in `runs/sequence_20260925/early_stop_monitor.json`.

The first run validates every 1,000 training batches. Runs 2–5 validate exactly at multiples of 25,000 batches, with extra epoch-end validation disabled. Early stopping is checked after each completed validation. For runs 2–5, the 50,000-step patience corresponds to two consecutive 25,000-step checks without a new best EER. The different validation cadence also changes which checkpoints can be selected as best in run 1 versus runs 2–5. In the first run, one validation took roughly seven minutes compared with roughly five and a half minutes for 1,000 training batches.

## Test evaluation

Start `./scripts/start_augmentation_evaluation.sh` to evaluate all five best checkpoints sequentially in conda `antispoof3`, inside the `augmentation-test-evaluation` tmux session. The runner calls the existing `evaluation/eval.sh` with a private working-directory `.env` and the saved model configuration for each experiment. A private launcher points to `evaluation/augmentation_evaluation.py`, which executes the original evaluator with MLOP's native `noop` mode because the tracker server is currently unreachable. Metrics are tracked locally in CSV/JSON. It preserves the original evaluator and audio preparation, including random cropping, 16 kHz resampling, preemphasis, a 64,600-sample window, and disabled TTA/window slicing.

The configured evaluation list contains 18 test datasets and 8 additional dev datasets. Four single-class test datasets (`hds`, `elevenlabs_ours_test`, `openstt_plus_plus`, `syntetic_dysathria`) have undefined EER and are recorded as `N/A`; no extra audio is added. The other 22 datasets are evaluated through `eval.sh`.

Monitor `augmentation-experiments/test_evaluation/status.json` or attach with `tmux attach -t augmentation-test-evaluation`. Per-experiment logs are `test_evaluation/01..05/evaluation.log`. Scores are saved by the original evaluator under each training run's `evaluation/<checkpoint>/` directory and linked from `test_evaluation/01..05/scores`.

The runner updates `test_evaluation/metrics.csv`, `eer_matrix.csv`, and `results.md` as each dataset finishes. A result is accepted only when the score count, audio paths, and labels exactly match the input CSV and all scores are finite. Restarting the job skips completed experiments and datasets with matching input/configuration signatures. Original-loader audio failures still use its silence fallback and are visible in the evaluation logs.

## Additional combinations, 28 October 2026

Seven additional runs continue the 300M series on the original 52 train / 9 validation sources. The order is:

| Number | Profile | Codec | Waveform | RawBoost | Feature SpecAugment |
|---:|---|:---:|:---:|:---:|:---:|
| 06 | codec + waveform | on | on | off | off |
| 07 | codec + RawBoost | on | off | on | off |
| 08 | codec + SpecAugment | on | off | off | on |
| 09 | all without codec | off | on | on | on |
| 10 | all without RawBoost | on | on | off | on |
| 11 | all without SpecAugment | on | on | on | off |
| 12 | all without waveform | on | off | on | on |

Start with `bash scripts/start_augmentation_combinations.sh`. The tmux session is `augmentation-combinations`; tmux starts in Conda base, training runs in `antispoof3` through the existing `train/train.sh`. State is in `runs/combinations_20261028/status.json`; definitions and the protocol are saved as `experiments.json` and `protocol.json`. Each experiment has its own `06..12.env`, `06..12.log`, completion marker and `outputs/augmentation_w2v2x300m_<number>_<profile>/run_*/` directory. Private environment files are excluded from Git. Before every run the repository `.env` tracking names (`WANDB_RUN_NAME`, `MLOP_RUN`) are updated. Earlier experiment outputs and completion markers remain untouched.

All seven use batch 32 per GPU, validation batch 32, gradient accumulation 1, six GPUs with BF16 FSDP, lr=1e-5, at most 10 epochs, validation every 25000 batches, no additional epoch-end validation, and early stopping after 50000 batches without a better pooled validation EER. Only the best checkpoint is retained per run. A successful early stop advances to the next profile; a process failure stops the queue for inspection. Pretrained 300M weights are loaded offline from the existing cache; each experiment starts from those pretrained weights, with no checkpoint continuation from the previous profile.

The probabilities match the earlier series: the original-audio branch has probability 0.7; codec uses probability 0.6 on the augmented branch; enabled waveform transforms and RawBoost each use probability 0.2, RawBoost algorithm 5. Enabled feature masking uses the original training-only time and channel masks (probability 0.2, maximum fraction 0.1). SpecAugment here operates on SSL features before the bridge, as in experiment 05.

These new profiles opt into `safe_audio_shapes: true`. The augmentor converts a one-dimensional mono item back to a channel-first tensor before Compose, which requires batch/channel/time dimensions. Speed perturbation uses integer sample rates in this mode, and transformation exceptions propagate to the existing dataset error handler instead of returning None. This addresses the shape-related augmentation skips observed in experiments 03/04. Legacy configs without the flag retain their previous behavior. Consequently the new runs use a corrected augmentation implementation; comparisons with the earlier waveform/RawBoost runs must account for their documented skipped samples. Real per-transform, combined waveform/RawBoost, MP3-to-augmentor and legacy-compatibility checks are in `tests/test_augmentation_combinations.py`.

### Test evaluation of combinations 06–12

Started on 3 November 2026 with `bash scripts/start_combination_evaluation.sh`, tmux session `augmentation-combinations-test` (Conda base for tmux, antispoof3 for evaluation). All seven best checkpoints are evaluated sequentially through the existing `evaluation/eval.sh`, using saved training model configurations. The shared all-CSV queue and `evaluation/single_class_evaluation.py` preserve the original audio loading, mono/resampling/preemphasis, random crop/pad to 64600 samples, model forward and score export. TTA/window slicing are off; feature masking is inactive in eval mode. Batch 48 per GPU, six GPUs, BF16 FSDP, the existing 300M cache is used offline.

All 26 input CSVs (3367131 rows per model; 18 test and 8 reference dev datasets) are included. The four single-class datasets are evaluated first; all scores are saved and only EER/minDCF/CLLR are N/A. The queue rejects incomplete, reordered, incorrectly labelled or nonfinite score CSVs. A failing model stops the queue for inspection; restart validates saved scores and resumes unfinished subsets with matching signatures.

Artifacts are under `test_evaluation_combinations_20261103/`: `status.json`, `experiments.json`, `test_manifest.json`, `results.md`, `metrics.csv`, `eer_matrix.csv`. Per-model score CSVs are `06/scores/<subset>.csv` through `12/scores/<subset>.csv`; columns are `audio_path,score_spoof,score_bonafide,label`. Logs are `06/evaluation.log` through `12/evaluation.log`. Private checkpoint views link original weights and keep new scores separate from old evaluations. Tracking names are set in `.env` before each evaluation; MLOP uses noop and artifacts are local.
