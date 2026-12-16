import mlop
import os
from typing import Optional
from accelerate.tracking import GeneralTracker, on_main_process
from torch.utils.tensorboard import SummaryWriter  # Added import


class MlopTracker(GeneralTracker):
    name = "mlop"
    requires_logging_directory = False

    @on_main_process
    def __init__(
        self,
        run_name: str,
        project: Optional[str] = None,
        settings: Optional[mlop.Settings] = None,
        logging_dir: Optional[str] = None,
        **kwargs
    ):
        self.run_name = run_name
        self.project = project or run_name

        # Initialize mlop with provided parameters
        init_kwargs = {
            "project": self.project,
            "name": run_name
        }

        if settings is not None:
            init_kwargs["settings"] = settings

        # Allow additional kwargs to be passed through (including config)
        init_kwargs.update(kwargs)

        self.op = mlop.init(**init_kwargs)

        if logging_dir:
            self.logging_dir = logging_dir

    @property
    def tracker(self):
        return self.op

    @on_main_process
    def store_init_configuration(self, values: dict):
        pass

    @on_main_process
    def log(self, values: dict, step: Optional[int] = None):
        try:
            if hasattr(self.op, 'log'):
                self.op.log(values, step=step)
            elif hasattr(mlop, 'log'):
                mlop.log(values, step=step)
        except Exception as e:
            # Never let logging kill training
            print(f"[MlopTracker] logging failed (non-fatal): {e}")


class TensorBoardTracker(GeneralTracker):
    """TensorBoard tracker for Accelerate."""
    name = "tensorboard"
    requires_logging_directory = True

    @on_main_process
    def __init__(
        self,
        run_name: str,
        logging_dir: str,
        **kwargs
    ):
        self.run_name = run_name
        self.logging_dir = logging_dir

        # Create TensorBoard writer
        self.writer = SummaryWriter(log_dir=os.path.join(logging_dir, run_name))

    @property
    def tracker(self):
        return self.writer

    @on_main_process
    def store_init_configuration(self, values: dict):
        # Store configuration as text in TensorBoard
        config_str = "\n".join([f"{k}: {v}" for k, v in values.items()])
        self.writer.add_text("config", config_str, 0)

    @on_main_process
    def log(self, values: dict, step: Optional[int] = None):
        # Log values to TensorBoard
        for key, value in values.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(key, value, step)
            elif isinstance(value, str):
                self.writer.add_text(key, value, step)

    @on_main_process
    def close(self):
        """Close the TensorBoard writer."""
        self.writer.close()


def init_trackers(cfg, log_with_str):
    """
    Initializes trackers based on log_with_str.
    Returns list of tracker instances and init kwargs for accelerator.
    """
    trackers = []
    init_kwargs = {}

    # Check what trackers to initialize
    log_with = [s.strip().lower() for s in log_with_str.split(",")] if log_with_str else []

    # MLOP Tracker
    if "mlop" in log_with:
        mlop_settings = mlop.Settings()
        mlop_settings.url_app = os.getenv("MLOP_URL_APP")
        mlop_settings.url_api = os.getenv("MLOP_URL_API")
        mlop_settings.url_ingest = os.getenv("MLOP_URL_INGEST")
        mlop_settings.url_py = os.getenv("MLOP_URL_PY")
        mlop_settings.x_file_stream_timeout_seconds = 5

        mlop_project = os.getenv("MLOP_PROJECT", os.getenv("WANDB_PROJECT_NAME", "default_project"))

        mlop_tracker = MlopTracker(
            run_name=os.getenv("MLOP_RUN", os.getenv("WANDB_RUN_NAME","mlop_run")),
            project=mlop_project,
            settings=mlop_settings
        )
        trackers.append(mlop_tracker)

        # Add to init kwargs
        init_kwargs["mlop"] = {
            "project": mlop_project,
            "settings": mlop_settings
        }

    # TensorBoard Tracker
    if "tensorboard" in log_with:
        # Get logging directory from config or environment
        logging_dir = getattr(cfg, "logging_dir", None) or os.getenv("LOGGING_DIR", "logs")

        tensorboard_tracker = TensorBoardTracker(
            run_name=os.getenv("TENSORBOARD_RUN_NAME", os.getenv("WANDB_RUN_NAME", "tensorboard_run")),
            logging_dir=logging_dir
        )
        trackers.append(tensorboard_tracker)

        # Ensure logging directory exists
        os.makedirs(logging_dir, exist_ok=True)

    # WandB Tracker (if you want to keep existing WandB support)
    if "wandb" in log_with:
        # Initialize wandb if needed
        import wandb
        wandb_project = os.getenv("WANDB_PROJECT_NAME", "default_project")
        wandb_run_name = os.getenv("WANDB_RUN_NAME", "wandb_run")

        # WandB will be initialized by Accelerate automatically
        init_kwargs["wandb"] = {
            "project": wandb_project,
            "name": wandb_run_name
        }

    return trackers, init_kwargs


# For backward compatibility
def init_mlop_tracker(cfg, log_with_str):
    """
    DEPRECATED: Use init_trackers instead.
    Kept for backward compatibility.
    """
    trackers, init_kwargs = init_trackers(cfg, log_with_str)

    # Extract mlop tracker if exists
    mlop_tracker = None
    for tracker in trackers:
        if isinstance(tracker, MlopTracker):
            mlop_tracker = tracker
            break

    # Extract mlop settings
    mlop_settings = None
    if "mlop" in init_kwargs and "settings" in init_kwargs["mlop"]:
        mlop_settings = init_kwargs["mlop"]["settings"]

    return mlop_tracker, init_kwargs, mlop_settings
