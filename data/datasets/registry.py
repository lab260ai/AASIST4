"""
Dataset registry for managing and accessing dataset classes.
"""
from typing import Dict, Type, List, Optional, Any
from torch.utils.data import Dataset
import logging
import os
from tqdm import tqdm
from datasets import load_dataset
from datasets import Dataset as HFDataset
import pyarrow as pa
import pyarrow.ipc as ipc

import pandas as pd

from data.datasets.base import FusedTrainDataset
from utils.formating import format_label

# Will be populated by dataset modules
DATASETS: Dict[str, Type[Dataset]] = {}


def register_dataset(name: str, dataset_class: Type[Dataset]) -> None:
    """
    Register a dataset class with the given name.

    Args:
        name (str): Name to register the dataset under
        dataset_class (Type[Dataset]): Dataset class to register
    """
    if name in DATASETS:
        logging.warning(f"Dataset {name} already registered, overwriting")
    DATASETS[name] = dataset_class


def get_dataset(name: str) -> Type[Dataset]:
    """
    Get a dataset class by name.

    Args:
        name (str): Name of the dataset

    Returns:
        Type[Dataset]: Dataset class

    Raises:
        KeyError: If dataset name is not registered
    """
    if name not in DATASETS:
        raise KeyError(f"Dataset {name} not registered")
    return DATASETS[name]


def list_datasets() -> List[str]:
    """
    List all registered dataset names.

    Returns:
        List[str]: List of dataset names
    """
    return list(DATASETS.keys())


def _csv_path_configured(csv_path: Optional[str]) -> bool:
    """Return True when a single-CSV training path is explicitly configured."""
    if csv_path is None:
        return False
    if isinstance(csv_path, str):
        normalized = csv_path.strip()
        return normalized not in ("", "null", "None")
    return bool(csv_path)


def load_train_dataset_from_csv(
    csv_path: str,
    apply_codec: bool = True,
    apply_augs: bool = True,
    dataset_name: str = "single_csv",
    audio_root: Optional[str] = None,
) -> HFDataset:
    """
    Load a HuggingFace Dataset from a two-column metadata CSV (audio_path, label).
    """
    csv_path = os.path.expanduser(str(csv_path))
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"train_single_csv not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_columns = {"audio_path", "label"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path}: missing required columns {sorted(missing)}; "
            f"expected columns: audio_path, label"
        )

    if audio_root:
        from data.csv_validation import resolve_audio_path
        df["audio_path"] = df["audio_path"].map(lambda p: resolve_audio_path(p, audio_root))
    df = df[list(required_columns)].copy()
    df["label"] = df["label"].apply(format_label)
    df = df.dropna(subset=["audio_path", "label"])

    if df.empty:
        raise ValueError(f"{csv_path}: no valid rows after loading metadata")

    dataset = HFDataset.from_pandas(df, preserve_index=False)
    dataset = dataset.add_column("dataset_name", [dataset_name] * len(dataset))
    dataset = dataset.add_column("apply_codec", [apply_codec] * len(dataset))
    dataset = dataset.add_column("apply_augs", [apply_augs] * len(dataset))
    return dataset


def subsample_dataset_by_percent(dataset, percent: float, seed: int = 42):
    """
    Return a subset of ``dataset`` containing ``percent``% of its samples.

    Subsampling is applied per dataset before fusion so each source keeps
    the same relative share in the combined training set.
    """
    if percent >= 100:
        return dataset
    if percent <= 0:
        raise ValueError(f"train_data_percent must be in (0, 100], got {percent}")

    n_total = len(dataset)
    n_select = max(1, round(n_total * percent / 100))
    if n_select >= n_total:
        return dataset

    return dataset.shuffle(seed=seed).select(range(n_select))


def load_arrow_dataset(arrow_path: str) -> HFDataset:
    """Load either an Arrow IPC file or a Hugging Face Arrow stream."""
    with open(arrow_path, "rb") as source:
        is_ipc_file = source.read(6) == b"ARROW1"

    if not is_ipc_file:
        return load_dataset("arrow", data_files=arrow_path, split="train")

    # The project's metadata converter writes IPC files with ipc.new_file,
    # whereas Hugging Face's Arrow loader expects the streaming IPC format.
    # Memory mapping keeps the backing buffers off the Python heap.
    source = pa.memory_map(arrow_path, "r")
    table = ipc.open_file(source).read_all()
    return HFDataset(table)


def load_datasets(
    ds_dict: Dict[str, Dict[str, Any]],
    ds_cfg: Dict[str, Any],
    aug_cfg: Optional[Dict[str, Any]] = None
) -> FusedTrainDataset:
    """
    Load and combine multiple datasets for training.

    Args:
        ds_dict (Dict[str, Dict[str, Any]]): Dictionary mapping dataset names to their configs
        ds_cfg (Dict[str, Any]): Global dataset configuration
        aug_cfg (Optional[Dict[str, Any]]): Augmentation configuration

    Returns:
        FusedTrainDataset: Combined dataset
    """
    train_data_percent = ds_cfg.get("train_data_percent", 100)
    subset_seed = ds_cfg.get("train_data_subset_seed", 42)

    train_single_csv = ds_cfg.get("train_single_csv")
    if _csv_path_configured(train_single_csv):
        logging.info(
            "Loading training data from single CSV (ignoring data.train): %s",
            train_single_csv,
        )
        apply_codec = ds_cfg.get("train_single_apply_codec", True)
        apply_augs = ds_cfg.get("train_single_apply_augs", True)
        dataset = load_train_dataset_from_csv(
            csv_path=train_single_csv,
            apply_codec=apply_codec,
            apply_augs=apply_augs,
            audio_root=ds_cfg.get("csv_audio_root"),
        )
        if train_data_percent < 100:
            n_before = len(dataset)
            dataset = subsample_dataset_by_percent(
                dataset,
                percent=train_data_percent,
                seed=subset_seed,
            )
            logging.info(
                "Single CSV dataset: using %d/%d samples (%.1f%%)",
                len(dataset),
                n_before,
                train_data_percent,
            )
        return FusedTrainDataset(
            [dataset],
            apply_codec=bool(ds_cfg.get("codec_prob", 0.0)),
            apply_augs=aug_cfg is not None,
            codec_prob=ds_cfg.get("codec_prob", None),
            aug_cfg=aug_cfg,
            max_audio_length=ds_cfg.get("max_audio_length", 64600),
            use_orig_audio_prob=ds_cfg.get("use_orig_audio_prob", 0.3),
        )

    all_datasets = []
    for ds_name, cfg in tqdm(ds_dict.items(), desc="Initializing training datasets from arrow..."):
        arrow_path = cfg.get("arrow_path")
        if arrow_path is None and cfg.get("annot"):
            arrow_path = os.path.splitext(cfg["annot"])[0] + ".arrow"

        if not arrow_path:
            raise ValueError(
                f"Dataset '{ds_name}' does not have 'arrow_path' and cannot infer it from 'annot'"
            )
        if not os.path.exists(arrow_path):
            raise FileNotFoundError(
                f"Arrow file for dataset '{ds_name}' not found: {arrow_path}. "
                "Generate it with metadata-to-arrow conversion script first."
            )

        dataset = load_arrow_dataset(arrow_path)
        if train_data_percent < 100:
            n_before = len(dataset)
            dataset = subsample_dataset_by_percent(
                dataset,
                percent=train_data_percent,
                seed=subset_seed,
            )
            logging.info(
                "Dataset '%s': using %d/%d samples (%.1f%%)",
                ds_name,
                len(dataset),
                n_before,
                train_data_percent,
            )
        dataset = dataset.add_column("dataset_name", [ds_name] * len(dataset))
        force_codec = ds_cfg.get("force_apply_codec")
        force_augs = ds_cfg.get("force_apply_augs")
        apply_codec = cfg.get("apply_codec", False) if force_codec is None else bool(force_codec)
        apply_augs = cfg.get("apply_augs", False) if force_augs is None else bool(force_augs)
        dataset = dataset.add_column("apply_codec", [apply_codec] * len(dataset))
        dataset = dataset.add_column("apply_augs", [apply_augs] * len(dataset))
        all_datasets.append(dataset)

    return FusedTrainDataset(
        all_datasets,
        apply_codec=bool(ds_cfg.get("codec_prob", 0.0)),
        apply_augs=aug_cfg is not None,
        codec_prob=ds_cfg.get("codec_prob", None),
        aug_cfg=aug_cfg,
        max_audio_length=ds_cfg.get("max_audio_length", 64600),
        use_orig_audio_prob=ds_cfg.get("use_orig_audio_prob", 0.3),
    )


def load_val_datasets(
    ds_dict: Dict[str, Dict[str, Any]],
    ds_cfg: Dict[str, Any],
    aug_cfg: Optional[Dict[str, Any]] = None
) -> Dict[str, Dataset]:
    """
    Load multiple validation datasets.

    Args:
        ds_dict (Dict[str, Dict[str, Any]]): Dictionary mapping dataset names to their configs
        ds_cfg (Dict[str, Any]): Global dataset configuration
        aug_cfg (Optional[Dict[str, Any]]): Augmentation configuration

    Returns:
        Dict[str, Dataset]: Dictionary mapping dataset names to dataset instances
    """
    if _csv_path_configured(ds_cfg.get("val_csv_dir")):
        from data.csv_validation import load_csv_validation
        return load_csv_validation(ds_cfg)

    # Create metadata directory if needed
    if ds_cfg.get("create_annots", False) and ds_dict:
        # Extract the metadata directory from the first dataset's annot path
        first_ds = next(iter(ds_dict.values()))
        if "annot" in first_ds:
            metadata_dir = os.path.dirname(first_ds["annot"])
            os.makedirs(metadata_dir, exist_ok=True)

    all_datasets = {}
    for ds_name, cfg in tqdm(ds_dict.items(), desc="Initializing validation datasets..."):
        dataset_class = get_dataset(ds_name)
        all_datasets[ds_name] = dataset_class(
            **cfg,
            save_annot=ds_cfg.get("create_annots", False),
            subset=ds_cfg.get("subset", "dev"),
            aug_cfg=aug_cfg,
            codec_prob=ds_cfg.get("codec_prob", None),
            use_orig_audio_prob=ds_cfg.get("use_orig_audio_prob", 1.0),
            # Keep crop/pad length consistent with config across train/val.
            max_audio_lenght=64600
        )
    return all_datasets
