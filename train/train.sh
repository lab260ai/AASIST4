#!/bin/bash
ENV_FILE_PATH=${ENV_FILE_PATH:-.env}

[ -f "$ENV_FILE_PATH" ] && set -a && source "$ENV_FILE_PATH" && set +a

cd "$PROJECT_ROOT"

# --- Kill any leftover GPU processes from previous crashed runs ---
# Uncomment if stale processes are a recurring problem:
# pkill -f "accelerate.commands.launch" 2>/dev/null; sleep 2

# --- NCCL tuning for FSDP stability ---
# Use SHM (shared memory) transport for intra-node; avoids flaky P2P issues
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0

# Increase NCCL buffering to reduce likelihood of timeout on large all-gathers
export NCCL_BUFFSIZE=16777216          # 16 MB (default is 4 MB)

# Enable useful NCCL debug info (set to TRACE for full debugging)
export NCCL_DEBUG=WARN

# Ensure async error handling so a failed rank doesn't silently hang
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# # Increase NCCL timeout (default 600s = 10min; set higher if needed)
# export NCCL_TIMEOUT=1800000            # 30 minutes in ms

# Avoid NCCL using the network stack for single-node multi-GPU
export NCCL_NET_GDR_LEVEL=0

HYDRA_FULL_ERROR=1 python -m accelerate.commands.launch --config_file "$ACCELERATE_CONFIG_PATH" "$TRAIN_SCRIPT_PATH" "$@"
