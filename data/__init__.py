"""
Data module for audio anti-spoofing tasks.
"""
from data.datasets import (
    BaseTrainDataset,
    FusedTrainDataset,
    register_dataset,
    get_dataset,
    list_datasets,
    load_datasets,
    load_val_datasets,
    DATASETS
)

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
