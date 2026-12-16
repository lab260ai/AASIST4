#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /miniconda3/etc/profile.d/conda.sh
conda activate base
session=multi-segment-evaluation
mkdir -p multi-segment-evaluation
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Session $session already exists."
    exit 1
fi
printf -v command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && set -o pipefail && python -u scripts/run_multisegment_evaluation.py 2>&1 | tee -a multi-segment-evaluation/runner.log; exec bash' "$PWD"
tmux new-session -d -s "$session" "bash -c $(printf '%q' "$command")"
echo "Started $session. Status: $PWD/multi-segment-evaluation/status.json"
