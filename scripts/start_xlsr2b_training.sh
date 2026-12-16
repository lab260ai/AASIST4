#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /miniconda3/etc/profile.d/conda.sh
conda activate base
session=xlsr2b-training
state_dir="$PWD/model-experiments/xlsr2b_20261017"
previous="$PWD/model-experiments/xlsr1b_resume_20261016"
test -f "$state_dir/train.env"
test -f "$previous/status.json"
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Session $session already exists."
    exit 1
fi
printf -v command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && set -o pipefail && python -u scripts/run_xlsr1b_training.py --model-size 2b --max-epochs 5 --state-dir %q --wait-for-state-dir %q --disable-early-stopping 2>&1 | tee -a %q; exec bash' "$PWD" "$state_dir" "$previous" "$state_dir/runner.log"
tmux new-session -d -s "$session" "bash -c $(printf '%q' "$command")"
echo "Started $session. Status: $state_dir/status.json"
