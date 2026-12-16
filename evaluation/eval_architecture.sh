#!/usr/bin/env bash
set -euo pipefail
# Separate counterpart of eval.sh: the existing evaluator and launcher stay unchanged.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
checkpoint="$1"
test_dir="$2"
output_dir="$3"
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi
export MODEL_PATH="$checkpoint"
export ARCH_TEST_DIR="$test_dir"
export ARCH_EVAL_OUTPUT="$output_dir"
HYDRA_FULL_ERROR=1 python -m accelerate.commands.launch --config_file "$PROJECT_ROOT/configs/accelerate_config.yaml" "$PROJECT_ROOT/evaluation/architecture_eval.py"
