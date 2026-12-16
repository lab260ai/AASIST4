#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /miniconda3/etc/profile.d/conda.sh
conda activate base
session=xlsr1b-resume
state_dir="$PWD/model-experiments/xlsr1b_resume_20261016"
checkpoint="$PWD/outputs/w2v2x1b_2mlp_mlp_aasist_original_data/run_2026-10-10_12-07-32/checkpoints/step_100000.pt"
test -f "$state_dir/train.env"
test -d "$checkpoint"
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Session $session already exists."
    exit 1
fi
printf -v command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && set -o pipefail && python -u scripts/run_xlsr1b_training.py --state-dir %q --resume-checkpoint %q --disable-early-stopping 2>&1 | tee -a %q; exec bash' "$PWD" "$state_dir" "$checkpoint" "$state_dir/runner.log"
tmux new-session -d -s "$session" "bash -c $(printf '%q' "$command")"
echo "Started $session. Status: $state_dir/status.json"
