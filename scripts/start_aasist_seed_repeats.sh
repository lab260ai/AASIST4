#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /miniconda3/etc/profile.d/conda.sh
conda activate base
session=aasist-seed-repeats
state_dir="$PWD/model-experiments/aasist_seed_repeats_20261121"
test -f "$state_dir/source.env"
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Session $session already exists."
    exit 1
fi
printf -v command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && set -o pipefail && python -u scripts/run_aasist_seed_repeats.py 2>&1 | tee -a %q; exec bash' "$PWD" "$state_dir/runner.log"
tmux new-session -d -s "$session" "bash -c $(printf '%q' "$command")"
echo "Started $session. Status: $state_dir/status.json"
