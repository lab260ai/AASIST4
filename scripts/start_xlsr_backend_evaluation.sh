#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /miniconda3/etc/profile.d/conda.sh
conda activate base
session=xlsr-backends-test-20261207
state_dir="$PWD/model-experiments/xlsr_backends_test_evaluation_20261207"
test -f "$state_dir/launch.env"
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Session $session already exists."
    exit 1
fi
printf -v command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u scripts/run_xlsr_backend_evaluation.py >> %q 2>&1; exec bash' "$PWD" "$state_dir/runner.log"
tmux new-session -d -s "$session" "bash -c $(printf '%q' "$command")"
echo "Started $session. Status: $state_dir/status.json"
