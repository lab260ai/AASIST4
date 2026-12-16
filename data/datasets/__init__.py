"""
Datasets package for audio anti-spoofing tasks.
"""
from data.datasets.base import BaseTrainDataset, FusedTrainDataset
from data.datasets.registry import (
    register_dataset,
    get_dataset,
    list_datasets,
    load_datasets,
    load_val_datasets,
    DATASETS
)

# Import all dataset modules to register them
import importlib
import pkgutil
from pathlib import Path

_pkg_name = __name__
_pkg_path = Path(__file__).parent
_exclude = {"__init__", "registry", "base", "base_datasets", "mixins"}

for module_info in pkgutil.iter_modules([str(_pkg_path)]):
    mod_name = module_info.name
    if mod_name in _exclude:
        continue
    importlib.import_module(f"{_pkg_name}.{mod_name}")

__all__ = [
    'BaseTrainDataset',
    'FusedTrainDataset',
    'register_dataset',
    'get_dataset',
    'list_datasets',
    'load_datasets',
    'load_val_datasets',
    'DATASETS'
]
