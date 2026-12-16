ENV_FILE_PATH=.env

[ -f "$ENV_FILE_PATH" ] && set -a && source "$ENV_FILE_PATH" && set +a

cd "$PROJECT_ROOT"
HYDRA_FULL_ERROR=1 python -m accelerate.commands.launch --config_file "$PROJECT_ROOT"/configs/accelerate_config.yaml "$PROJECT_ROOT"/evaluation/evaluation.py
