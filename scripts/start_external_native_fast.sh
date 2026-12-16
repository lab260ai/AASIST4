#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /miniconda3/etc/profile.d/conda.sh
conda activate base
session=external-native-fast-20261202
state_dir="$PWD/model-experiments/external_native_evaluation_20261201"
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Session $session already exists."
    exit 1
fi
conda run --no-capture-output -n antispoof3 python scripts/prepare_external_native_fast.py
printf -v command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u scripts/run_external_native_evaluation.py --fast >> %q 2>&1; exec bash' "$PWD" "$state_dir/runner_fast.log"
tmux new-session -d -s "$session" "bash -c $(printf '%q' "$command")"
echo "Started $session. Status: $state_dir/status.json"
