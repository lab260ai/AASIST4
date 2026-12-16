#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /miniconda3/etc/profile.d/conda.sh
conda activate base
session=aasist-separate-tests-20261129
state_dir="$PWD/model-experiments/separate_test_queues_20261129"
mkdir -p "$state_dir"
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Session $session already exists."
    exit 1
fi
# Resume background downloads too after a server reboot. Finished model files
# stay cached, and the prefetcher verifies their published SHA256 values.
antideepfake_download_complete=$(python3 -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(int(p.exists() and json.loads(p.read_text()).get("state")=="complete"))' "$state_dir/antideepfake_download.json")
if [[ "$antideepfake_download_complete" != 1 ]] && ! tmux has-session -t antideepfake-download 2>/dev/null; then
    printf -v download_command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && python -u scripts/prefetch_antideepfake.py >> %q 2>&1' "$PWD" "$state_dir/antideepfake_download.log"
    tmux new-session -d -s antideepfake-download "bash -c $(printf '%q' "$download_command")"
fi
printf -v command 'cd %q && source /miniconda3/etc/profile.d/conda.sh && conda activate antispoof3 && set -o pipefail && python -u scripts/run_separate_test_evaluations.py 2>&1 | tee -a %q; exec bash' "$PWD" "$state_dir/runner.log"
tmux new-session -d -s "$session" "bash -c $(printf '%q' "$command")"
echo "Started $session. Status: $state_dir/status.json"
