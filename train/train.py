import sys
import os
import json

# Set TMPDIR to a larger partition to avoid "No space left on device" errors
# especially when using pydub/ffmpeg which create temp files.
# Make sure this directory exists: mkdir -p /data/home/maslov/tmp
os.environ["TMPDIR"] = "/data/additional/maslov/tmp"

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sympy.logic.boolalg import false
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from accelerate import Accelerator
from accelerate.utils import DistributedType, DataLoaderConfiguration, set_seed
from transformers import get_cosine_schedule_with_warmup
from functools import partial

import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf
from loguru import logger

from trainer import Trainer
from utils import produce_evaluation_file, print_system_info, copy_configs_to_output
from data.datasets import load_datasets, load_val_datasets
from utils.tracker import init_trackers  # Changed from init_mlop_tracker

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="hydra")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch_audiomentations.*")
warnings.filterwarnings("ignore", message=".*torchaudio._backend.utils.info has been deprecated.*")
warnings.filterwarnings("ignore", message=".*AudioMetaData has been deprecated.*")
warnings.filterwarnings("ignore", message=".*load_with_torchcodec.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio.*")


def enable_flash_attention_2():
    """Enable Flash Attention 2 via PyTorch's SDPA backend if available.

    This function configures PyTorch to use Flash Attention 2 backend
    for scaled dot product attention (SDPA) operations, which are used
    by nn.MultiheadAttention. Requires PyTorch 2.0+ and CUDA.

    Note: For best performance, install flash-attn package:
    pip install flash-attn --no-build-isolation
    """
    try:
        # Check if CUDA is available
        if not torch.cuda.is_available():
            logger.warning("CUDA not available, Flash Attention 2 requires CUDA")
            return False

        # Check PyTorch version (SDPA requires 2.0+)
        torch_version = torch.__version__.split('+')[0]  # Remove +cuXXX suffix
        major, minor = map(int, torch_version.split('.')[:2])
        if major < 2:
            logger.warning(f"PyTorch version {torch.__version__} does not support SDPA backend (requires 2.0+)")
            return False

        # Try to enable Flash Attention 2 via SDPA backend
        # PyTorch 2.0+ uses SDPA (Scaled Dot Product Attention) which can use Flash Attention
        if hasattr(torch.backends.cuda, 'sdp_kernel'):
            try:
                # Configure SDPA to prefer Flash Attention 2
                # enable_flash=True: Use Flash Attention 2 (fastest, if available)
                # enable_mem_efficient=True: Fallback to memory-efficient attention
                # enable_math=False: Disable math backend (slowest, only as last resort)
                torch.backends.cuda.sdp_kernel(
                    enable_flash=True,
                    enable_math=False,
                    enable_mem_efficient=True
                )
                logger.info("✓ Flash Attention 2 enabled via SDPA backend")
                logger.info("  Note: Install 'flash-attn' package for optimal performance")
                return True
            except Exception as e:
                logger.warning(f"Could not configure SDPA kernel: {e}")
                logger.info("Falling back to default attention backend")
                return False
        else:
            # Alternative: Check if flash-attn package is installed
            try:
                import flash_attn  # noqa: F401
                logger.info("✓ flash-attn package detected (may require model code changes)")
                return True
            except ImportError:
                pass
            logger.warning("SDPA kernel configuration not available")
            logger.info("  Install flash-attn for Flash Attention 2: pip install flash-attn --no-build-isolation")
            return False
    except Exception as e:
        logger.warning(f"Error enabling Flash Attention 2: {e}")
        return False


@hydra.main(config_path=os.getenv("CONFIG_PATH"), config_name='config', version_base="1.1")
def main(cfg):
    logger.info("Training start")

    run_seed = cfg["train"].get("seed")
    if run_seed is not None:
        run_seed = int(run_seed)
        set_seed(run_seed)
        logger.info("Run seed: {} (Python, NumPy, PyTorch, CUDA and data sampler)", run_seed)

    # Enable Flash Attention 2 if available
    USE_FLASH_ATTENTION_2 = os.getenv("ENABLE_FLASH_ATTENTION2", "false").lower() == "true"
    if USE_FLASH_ATTENTION_2:
        flash_attn_enabled = enable_flash_attention_2()
        if flash_attn_enabled:
            logger.info("Using Flash Attention 2 for faster training")

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    copy_configs_to_output(project_root)

    log_with_str = os.getenv("LOG_WITH", "wandb")

    # Initialize all trackers based on LOG_WITH env var
    trackers, init_kwargs = init_trackers(cfg, log_with_str)  # Changed

    # Handle config for MLOP if enabled
    if "mlop" in init_kwargs and os.getenv("MLOP_CONFIG_DURING_INIT", "false").lower() == "true":
        init_kwargs["mlop"]["config"] = OmegaConf.to_container(cfg, resolve=True)

    # Initialize accelerator with trackers
    accelerator = Accelerator(
        log_with=trackers,  # Pass the list of trackers
        gradient_accumulation_steps=cfg["train"]["grad_accum_steps"],
        dataloader_config=(DataLoaderConfiguration(use_seedable_sampler=True, data_seed=run_seed)
                           if run_seed is not None else None),
        project_dir=os.getenv("LOGS_ROOT", "logs")  # Default value for TensorBoard
    )

    from utils.fsdp_precision import configure_fsdp_buffer_precision
    precision = configure_fsdp_buffer_precision(accelerator, cfg["train"].get("fsdp_buffer_dtype"))
    if precision is not None and accelerator.is_main_process:
        from hydra.core.hydra_config import HydraConfig
        from pathlib import Path
        (Path(HydraConfig.get().runtime.output_dir) / "fsdp_precision.json").write_text(
            json.dumps(precision, indent=2) + "\n"
        )
        logger.info("Explicit FSDP precision: {}", precision)

    if accelerator.is_main_process:
        logger.info("accelerator loaded")

    # Determine project name from environment variables
    if "mlop" in log_with_str.lower():
        project_name = os.getenv("MLOP_PROJECT", "default_project")
    elif "wandb" in log_with_str.lower():
        project_name = os.getenv("WANDB_PROJECT_NAME", "default_project")
    else:
        project_name = os.getenv("MLOP_PROJECT", "default_project")

    # Initialize trackers through accelerator
    accelerator.init_trackers(
        project_name=project_name,
        config=OmegaConf.to_container(cfg, resolve=True),
        init_kwargs=init_kwargs
    )
    if accelerator.is_main_process:
        logger.info("Trackers initialised")

    if accelerator.is_main_process:
        print_system_info()

    train_cfg = cfg["data"]["train_config"]
    if train_cfg.get("train_single_csv") not in (None, "", "null", "None"):
        if accelerator.is_main_process:
            logger.info(
                "Training from single CSV: {} (data.train and local/metadata are ignored)",
                train_cfg["train_single_csv"],
            )

    train_dataset = load_datasets(
        cfg["data"]["train"],
        ds_cfg=train_cfg,
        aug_cfg=cfg["augmentations"]
    )

    if accelerator.is_main_process:
        logger.info(f"Len of training dataset - {len(train_dataset)}")

    val_dataset = load_val_datasets(cfg["data"]["dev"],
                                    ds_cfg=cfg["data"]["dev_config"],
                                    aug_cfg=cfg["augmentations"])
    if accelerator.is_main_process:
        logger.info("Datasets initialised")

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(os.getenv("TRAIN_BATCH_SIZE")),
        num_workers=int(os.getenv("TRAIN_NUM_WORKERS")),
        shuffle=True,
        persistent_workers=False,
        prefetch_factor=2 if int(os.getenv("TRAIN_NUM_WORKERS")) > 0 else None,
        drop_last=True
    )

    val_loader = {
        name: DataLoader(
            ds,
            batch_size=int(os.getenv("VAL_BATCH_SIZE")),
            num_workers=int(os.getenv("VAL_NUM_WORKERS"))
        ) for name, ds in val_dataset.items()
    }
    if accelerator.is_main_process:
        logger.info("dataloaders initialised")

    model = instantiate(cfg["model"])

    if cfg["train"].get("fsdp_buffer_dtype") == "float32":
        from utils.fsdp_precision import prepare_fp32_batch_norm
        bn_count = prepare_fp32_batch_norm(model)
        if accelerator.is_main_process:
            logger.info("FP32 BatchNorm computation and running statistics: {} modules", bn_count)

    if run_seed is not None and accelerator.is_main_process:
        import hashlib
        from pathlib import Path
        from hydra.core.hydra_config import HydraConfig
        # Record newly initialized downstream weights to distinguish replicas.
        fingerprint = hashlib.sha256()
        for module_name in ("bridge", "aasist"):
            for name, tensor in getattr(model, module_name).named_parameters():
                fingerprint.update(f"{module_name}.{name}".encode())
                fingerprint.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        (Path(HydraConfig.get().runtime.output_dir) / "initialization.json").write_text(json.dumps({
            "seed": run_seed, "data_seed": run_seed,
            "python_hash_seed": os.getenv("PYTHONHASHSEED"),
            "downstream_initialization_sha256": fingerprint.hexdigest(),
            "aasist_class": type(model.aasist).__name__,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in model.parameters()),
        }, indent=2) + "\n")

    # Compile the model for faster training
    compiled = False
    if cfg["train"]["compile_model"]:
        try:
            logger.info("Compiling model with torch.compile...")

            model = torch.compile(model)
            compiled = True

        except Exception as e:
            logger.warning(f"Could not compile model: {e}")

    ssl_policy = cfg["model"]["config"].get("ssl_training")
    if ssl_policy is None:
        # Preserve the existing behavior for legacy configurations.
        for p in model.parameters():
            p.requires_grad = True
    elif accelerator.is_main_process:
        from hydra.core.hydra_config import HydraConfig
        from pathlib import Path
        summary = model.ssl_training_summary
        (Path(HydraConfig.get().runtime.output_dir) / 'trainability.json').write_text(
            json.dumps(summary, indent=2) + '\n'
        )
        logger.info("SSL policy {}: {} / {} trainable parameters; encoder blocks {}",
                    summary['mode'], summary['trainable_parameters'], summary['total_parameters'],
                    summary['trainable_encoder_layer_indices_zero_based'])

    # FSDP-compatible activation checkpointing for encoder only (optional from config)
    if (
        cfg["train"].get("fsdp_activation_checkpointing", False)
        and accelerator.distributed_type == DistributedType.FSDP
        and getattr(model.ssl_encoder, "_gradient_checkpointing", False)
    ):
        try:
            from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
                checkpoint_wrapper,
                apply_activation_checkpointing,
                CheckpointImpl,
            )
            from transformers.models.whisper.modeling_whisper import WhisperEncoderLayer

            non_reentrant_wrapper = partial(
                checkpoint_wrapper,
                checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            )
            apply_activation_checkpointing(
                model.ssl_encoder,
                checkpoint_wrapper_fn=non_reentrant_wrapper,
                check_fn=lambda m: isinstance(m, WhisperEncoderLayer),
            )
            if accelerator.is_main_process:
                logger.info("Applied FSDP-compatible activation checkpointing to encoder")
        except Exception as e:
            if accelerator.is_main_process:
                logger.warning(f"Could not apply FSDP activation checkpointing: {e}")


    params = model.count_parameters(trainable_only=ssl_policy is not None)
    logger.info(f"Total trainable parameters: {params['total']}")
    logger.info(f"SSL Encoder: {params['ssl_encoder']}")
    logger.info(f"Bridge: {params['bridge']}")
    logger.info(f"AASIST: {params['aasist']}")

    loss_fn = instantiate(cfg["loss"])
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight", "ln.weight", "bn.weight"]

    param_dict = {name: p for name, p in model.named_parameters() if p.requires_grad}

    params_with_decay = []
    params_no_decay = []

    for name, p in param_dict.items():
        if any(nd in name for nd in no_decay) or p.dim() == 1 or getattr(p, "_no_weight_decay", False):
            params_no_decay.append(p)
        else:
            params_with_decay.append(p)

    optimizer = AdamW(
        [
            {'params': params_with_decay, 'lr': cfg["train"]["lr"], "weight_decay": cfg["train"]["weight_decay"]},
            {'params': params_no_decay,    'lr': cfg["train"]["lr"], "weight_decay": 0.0}
        ],
        betas=cfg["train"]["betas"],
        eps=cfg["train"]["eps"],
    )

    warmup_steps = (
        int(cfg["train"]["max_epochs"]) * len(train_loader) // 10
        if not cfg["test_single_batch"] else 0
    )
    total_steps = int(cfg["train"]["max_epochs"]) * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    if accelerator.is_main_process:
        logger.info("Loss function, optimizer and scheduler initialised")

    train_loader, model, optimizer, scheduler, loss_fn = accelerator.prepare(
        train_loader,
        model,
        optimizer,
        scheduler,
        loss_fn
    )
    if cfg.get("continue_from_checkpoint", False):
        accelerator.load_state(cfg["continue_from_checkpoint"], load_kwargs={"weights_only": False})
    if accelerator.is_main_process:
        logger.info("Components are preqpared by accelerator")

    val_loader = {name: accelerator.prepare(dl) for name, dl in val_loader.items()}
    if accelerator.is_main_process:
        logger.info("Validation dataloader prepared")

    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        accelerator=accelerator,
        checkpoint_dir=cfg["save_path"],
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        val_fn=produce_evaluation_file,
        steps_to_eval=cfg["val"]["training_steps_to_eval"],
        max_epochs=cfg["train"]["max_epochs"],
        eval_after_epoch=os.getenv("EVAL_AFTER_EPOCH", "false").lower() == "true",
        eval_first=os.getenv("EVAL_FIRST", "false").lower() == "true",
        max_grad_norm=cfg["train"].get("max_grad_norm", 1.0),
        keep_best_only=cfg["train"].get("keep_best_only", True),
        early_stopping_patience_steps=cfg["train"].get("early_stopping_patience_steps"),
    )

    resume_steps = 0
    if cfg.get("continue_from_checkpoint"):
        from utils.checkpoint_utils import read_resume_progress
        resume_steps, saved_best_eer = read_resume_progress(cfg["continue_from_checkpoint"])
        trainer.best_eer = saved_best_eer
        trainer.current_eer = saved_best_eer
        trainer.best_step = resume_steps
        logger.info(f"Restored training progress: step {resume_steps}, best EER {saved_best_eer}")
    if not trainer.keep_best_only and not resume_steps:
        trainer.save_state(0)
    if cfg["test_single_batch"]:
        trainer.train_one_batch(cfg["single_batch_steps"])
    else:
        trainer.train(total_steps=resume_steps)

    # Close all trackers when training is done
    accelerator.end_training()


if __name__ == "__main__":
    main()
