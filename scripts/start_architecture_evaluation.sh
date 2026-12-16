#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /miniconda3/etc/profile.d/conda.sh
conda activate base
session=tts-test-evaluation
mkdir -p tts-architecture-experiments/test_evaluation
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Session $session already exists."
    exit 1
fi
printf -v command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && set -o pipefail && python -u scripts/run_architecture_evaluation.py 2>&1 | tee -a tts-architecture-experiments/test_evaluation/runner.log; exec bash' "$PWD"
tmux new-session -d -s "$session" "bash -c $(printf '%q' "$command")"
echo "Started $session"
