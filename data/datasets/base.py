"""
Compatibility shim: re-export base dataset classes from base_datasets.py
"""
from data.datasets.base_datasets import BaseTrainDataset, FusedTrainDataset

__all__ = [
    "BaseTrainDataset",
    "FusedTrainDataset",
]
