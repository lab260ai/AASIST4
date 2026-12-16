Run `./scripts/start_architecture_experiments.sh` from the project root. It starts
tmux in Conda base, then activates antispoof3 and invokes the sequential runner.
Each experiment uses `./train/train.sh` (the repository has no `train/.train.sh`).

The runner processes 01–36 in numeric order, requires MAX_EPOCHS=10, and sets
TRAIN_SINGLE_CSV, VAL_CSV_DIR, WANDB_RUN_NAME and MLOP_RUN in .env before each run.
Tracking names include the experiment family, category and numbered directory.
The original .env is backed up privately before the first run; the runner leaves
the final experiment settings in .env when finished.

CSV copies and logs are under tts-architecture-experiments/runs/sequence_20260905.
Original CSVs are never rewritten. raw_tts_examples_ru and multilingual_mtuci_speech are excluded as requested.
Other missing audio causes preflight to stop and produces a *.missing.tsv report.
Directory mappings are in data/csv_validation.py. M4A paths use existing sibling
OPUS copies where available; remaining M4A files are decoded with FFmpeg into
local WAV copies under the prepared directory. Training CSVs are prepared before
each run; validation CSVs are prepared once at runner startup.

Validation recursively includes all CSVs except root bonafide.csv. Each unique
file is scored once with a stable center crop, then its score contributes to each
CSV containing it. Single-class CSVs log class counts and metrics_defined=0;
EER/minDCF/CLLR are computed only for two-class sets. Overall metrics use unique
files and overall EER selects the best checkpoint. Legacy validation is unchanged
when VAL_CSV_DIR is unset. CSV inference errors stop the run instead of skipping
batches.

Inspect `status.json`, `runner.log`, and numbered logs such as `01.log`. Attach with
`tmux attach -t tts-architecture`. A failed experiment stops the loop. Completed
experiments have numbered *.completed.json markers; rerunning the same runner
state directory skips them, while an interrupted experiment restarts from scratch unless --resume-checkpoint is supplied.
The runner holds an exclusive lock to prevent duplicate sequences. It does not
stop any other training jobs or automatically resume model checkpoints.

Checkpoint retention: `train.keep_best_only: true` saves only improvements in
pooled validation EER. Once all ranks finish saving a new best checkpoint, older
step checkpoints in that run are removed. The initial step-0 checkpoint is not
saved in this mode. `checkpoints/best.json` records the best step, EER and path.
Set `train.keep_best_only=false` to restore checkpoint accumulation.
Experiment 01 was already running when this feature was added, so the tmux
checkpoint-retention window monitors its successful-save log messages and applies
the same cleanup without restarting training. Its log is `retention.log` in the
sequence directory; it exits after experiment 01 completes.

To resume a failed experiment, run the Python runner with the existing --state-dir
and --resume-checkpoint pointing to its complete best step_<number>.pt directory.
The runner skips completed experiments and applies this checkpoint only to the
first incomplete one. It reuses that run's output directory, restores model,
optimizer, scheduler and saved RNG state through Accelerate, restores best EER
from best.json, and skips elapsed epochs/batches toward the original MAX_EPOCHS.
The old checkpoints do not store the shuffled sampler permutation, so exact
sample ordering after a mid-epoch restart is not guaranteed. Later experiments
start fresh without inheriting the resume override.
