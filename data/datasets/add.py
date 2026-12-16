"""
Compatibility shim for ADD datasets. Re-exports split classes.
"""
from data.datasets.mixins import ADDDatasetMixin
from data.datasets.add2022_dataset import ADD2022
from data.datasets.test_data.add2022_track31_test_dataset import ADD22Track31Test
from data.datasets.test_data.add2022_track32_test_dataset import ADD22Track32Test
from data.datasets.add2022_adoption_dataset import ADD22Adoption
from data.datasets.add2023_track12_dataset import ADD23Track12
from data.datasets.test_data.add2023_track12_r_test_dataset import ADD23Track12TestR

__all__ = [
    "ADDDatasetMixin",
    "ADD2022",
    "ADD22Track31Test",
    "ADD22Track32Test",
    "ADD22Adoption",
    "ADD23Track12",
    "ADD23Track12TestR",
]
