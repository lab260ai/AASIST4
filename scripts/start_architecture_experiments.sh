#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /miniconda3/etc/profile.d/conda.sh
conda activate base
session=tts-architecture
state_dir="$PWD/tts-architecture-experiments/runs/sequence_20260905"
mkdir -p "$state_dir"
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Session $session already exists; inspect it with: tmux attach -t $session"
    exit 1
fi
printf -v command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && set -o pipefail && python -u scripts/run_architecture_experiments.py --state-dir %q 2>&1 | tee -a %q; exec bash' "$PWD" "$state_dir" "$state_dir/runner.log"
tmux new-session -d -s "$session" "bash -c $(printf '%q' "$command")"
echo "Started tmux session $session. Status: $state_dir/status.json"
