"""
Compatibility shim for asvspoof datasets.

Re-exports dataset classes from split modules to preserve imports in tests and user code.
"""
from data.datasets.mixins import ASVspoofDatasetMixin
from data.datasets.asvspoof2019_dataset_train import ASVspoof2019DatasetTrain
from data.datasets.test_data.asvspoof2019 import ASVspoof2019DatasetEval
from data.datasets.asvspoof5_dataset_train import ASVspoof5DatasetTrain
from data.datasets.asvspoof5_dataset_dev import ASVspoof5DatasetDev
from data.datasets.test_data.asvspoof5 import ASVspoof5DatasetEval
from data.datasets.asvspoof2021_dataset_la import ASVspoof2021DatasetLA
from data.datasets.asvspoof2021_dataset_df import ASVspoof2021DatasetDF

__all__ = [
    "ASVspoofDatasetMixin",
    "ASVspoof2019DatasetTrain",
    "ASVspoof2019DatasetEval",
    "ASVspoof5DatasetTrain",
    "ASVspoof5DatasetDev",
    "ASVspoof5DatasetEval",
    "ASVspoof2021DatasetLA",
    "ASVspoof2021DatasetDF",
]
