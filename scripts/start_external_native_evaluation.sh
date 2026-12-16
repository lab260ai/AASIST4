#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /miniconda3/etc/profile.d/conda.sh
conda activate base
state_dir="$PWD/model-experiments/external_native_evaluation_20261201"
mkdir -p "$state_dir"
session=external-native-tests-20261201
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Session $session already exists."
    exit 1
fi
weights_complete=$(python3 -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(int(p.exists() and json.loads(p.read_text()).get("state")=="complete"))' "$state_dir/weights_status.json")
if [[ "$weights_complete" != 1 ]] && ! tmux has-session -t external-native-download 2>/dev/null; then
    printf -v command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && python -u scripts/prefetch_external_native.py >> %q 2>&1' "$PWD" "$state_dir/prefetch.log"
    tmux new-session -d -s external-native-download "bash -c $(printf '%q' "$command")"
fi
printf -v command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u scripts/run_external_native_evaluation.py >> %q 2>&1; exec bash' "$PWD" "$state_dir/runner.log"
tmux new-session -d -s "$session" "bash -c $(printf '%q' "$command")"
echo "Started $session. Status: $state_dir/status.json"
