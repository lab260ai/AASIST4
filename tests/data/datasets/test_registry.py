"""
Unit tests for the dataset registry.
"""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
import pyarrow as pa
import pyarrow.ipc as ipc

from data.datasets.registry import (
    register_dataset,
    get_dataset,
    list_datasets,
    load_datasets,
    load_val_datasets,
    load_train_dataset_from_csv,
    load_arrow_dataset,
    subsample_dataset_by_percent,
    DATASETS
)


class TestRegistry(unittest.TestCase):
    """Tests for dataset registry functions."""

    def setUp(self):
        """Set up test environment."""
        # Clear the registry before each test
        DATASETS.clear()

        # Create mock dataset classes
        self.dataset_class1 = MagicMock()
        self.dataset_class2 = MagicMock()

    def test_register_dataset(self):
        """Test registering a dataset."""
        register_dataset("test_dataset", self.dataset_class1)
        self.assertIn("test_dataset", DATASETS)
        self.assertEqual(DATASETS["test_dataset"], self.dataset_class1)

    def test_register_dataset_overwrite(self):
        """Test overwriting a registered dataset."""
        register_dataset("test_dataset", self.dataset_class1)
        register_dataset("test_dataset", self.dataset_class2)
        self.assertEqual(DATASETS["test_dataset"], self.dataset_class2)

    def test_get_dataset(self):
        """Test getting a registered dataset."""
        register_dataset("test_dataset", self.dataset_class1)
        dataset_class = get_dataset("test_dataset")
        self.assertEqual(dataset_class, self.dataset_class1)

    def test_get_dataset_not_registered(self):
        """Test getting a non-registered dataset."""
        with self.assertRaises(KeyError):
            get_dataset("nonexistent_dataset")

    def test_list_datasets(self):
        """Test listing registered datasets."""
        register_dataset("test_dataset1", self.dataset_class1)
        register_dataset("test_dataset2", self.dataset_class2)
        datasets = list_datasets()
        self.assertIn("test_dataset1", datasets)
        self.assertIn("test_dataset2", datasets)
        self.assertEqual(len(datasets), 2)

    def test_subsample_dataset_by_percent(self):
        """Test per-dataset subsampling before fusion."""
        from datasets import Dataset

        dataset = Dataset.from_dict({"audio_path": [f"/a/{i}.wav" for i in range(100)]})

        full = subsample_dataset_by_percent(dataset, percent=100, seed=42)
        self.assertEqual(len(full), 100)

        tenth = subsample_dataset_by_percent(dataset, percent=10, seed=42)
        self.assertEqual(len(tenth), 10)

        tiny = subsample_dataset_by_percent(dataset, percent=1, seed=42)
        self.assertEqual(len(tiny), 1)

        same_seed = subsample_dataset_by_percent(dataset, percent=10, seed=42)
        self.assertEqual(tenth["audio_path"], same_seed["audio_path"])

        with self.assertRaises(ValueError):
            subsample_dataset_by_percent(dataset, percent=0, seed=42)

    def test_load_train_dataset_from_csv(self):
        """Test loading training metadata directly from a CSV file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "train.csv"
            csv_path.write_text(
                "audio_path,label\n"
                "/tmp/a.wav,0\n"
                "/tmp/b.wav,1\n"
            )
            dataset = load_train_dataset_from_csv(str(csv_path))
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset[0]["audio_path"], "/tmp/a.wav")
            self.assertEqual(dataset[0]["label"], 0)
            self.assertEqual(dataset[0]["dataset_name"], "single_csv")

    def test_load_arrow_dataset_accepts_ipc_file(self):
        """The original metadata converter writes Arrow IPC file format."""
        with tempfile.TemporaryDirectory() as tmpdir:
            arrow_path = Path(tmpdir) / "metadata.arrow"
            table = pa.table({"audio_path": ["/tmp/a.wav"], "label": [1]})
            with pa.OSFile(str(arrow_path), "wb") as sink:
                with ipc.new_file(sink, table.schema) as writer:
                    writer.write_table(table)
            dataset = load_arrow_dataset(str(arrow_path))
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0]["audio_path"], "/tmp/a.wav")

    def test_load_datasets_from_single_csv(self):
        """Test that train_single_csv bypasses arrow-based data.train loading."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "train.csv"
            csv_path.write_text(
                "audio_path,label\n"
                "/tmp/a.wav,0\n"
                "/tmp/b.wav,1\n"
            )
            ds_cfg = {
                "train_single_csv": str(csv_path),
                "codec_prob": 0.0,
                "max_audio_length": 64600,
                "use_orig_audio_prob": 1.0,
            }
            result = load_datasets({}, ds_cfg, aug_cfg=None)
            self.assertEqual(len(result), 2)

    def test_load_datasets(self):
        """Fuse Arrow metadata using explicit and annotation-inferred paths."""
        with tempfile.TemporaryDirectory() as tmpdir:
            for name, paths, labels in (
                ("first", ["/tmp/a.wav", "/tmp/b.wav"], [0, 1]),
                ("second", ["/tmp/c.wav"], [1]),
            ):
                table = pa.table({"audio_path": paths, "label": labels})
                with pa.OSFile(str(Path(tmpdir) / f"{name}.arrow"), "wb") as sink:
                    with ipc.new_file(sink, table.schema) as writer:
                        writer.write_table(table)
            result = load_datasets({
                "test_dataset1": {"arrow_path": str(Path(tmpdir) / "first.arrow")},
                "test_dataset2": {"annot": str(Path(tmpdir) / "second.csv")},
            }, {"codec_prob": 0.0, "max_audio_length": 64400}, aug_cfg=None)
            self.assertEqual(len(result), 3)
            self.assertEqual(list(result.metadata["audio_path"]), ["/tmp/a.wav", "/tmp/b.wav", "/tmp/c.wav"])
            self.assertEqual(list(result.metadata["dataset_name"]), ["test_dataset1", "test_dataset1", "test_dataset2"])
            self.assertEqual(list(result.metadata["label"]), [0, 1, 1])
            self.assertEqual(list(result.metadata["apply_codec"]), [False] * 3)
            self.assertEqual(list(result.metadata["apply_augs"]), [False] * 3)
            self.assertEqual(result.max_audio_length, 64400)

    @patch('os.makedirs')
    def test_load_val_datasets(self, mock_makedirs):
        """Test loading validation datasets."""
        # Register mock dataset classes
        register_dataset("test_dataset1", self.dataset_class1)
        register_dataset("test_dataset2", self.dataset_class2)

        # Create mock dataset instances
        dataset_instance1 = MagicMock()
        dataset_instance2 = MagicMock()

        # Configure mock dataset classes to return mock instances
        self.dataset_class1.return_value = dataset_instance1
        self.dataset_class2.return_value = dataset_instance2

        # Create test config
        ds_dict = {
            "test_dataset1": {"root_dir": "/path/to/data1", "annot": "metadatas/test_dataset1.csv"},
            "test_dataset2": {"root_dir": "/path/to/data2", "annot": "metadatas/test_dataset2.csv"}
        }
        ds_cfg = {
            "create_annots": True,
            "subset": "dev",
            "codec_prob": 0.5
        }
        aug_cfg = {"some_aug": "config"}

        # Call load_val_datasets
        result = load_val_datasets(ds_dict, ds_cfg, aug_cfg)

        # Check that os.makedirs was called
        mock_makedirs.assert_called_once_with("metadatas", exist_ok=True)

        # Check that dataset classes were instantiated with correct args
        self.dataset_class1.assert_called_once_with(
            root_dir="/path/to/data1",
            annot="metadatas/test_dataset1.csv",
            save_annot=True,
            subset="dev",
            aug_cfg=aug_cfg,
            codec_prob=0.5,
            use_orig_audio_prob=1.0,
            max_audio_lenght=64600
        )

        self.dataset_class2.assert_called_once_with(
            root_dir="/path/to/data2",
            annot="metadatas/test_dataset2.csv",
            save_annot=True,
            subset="dev",
            aug_cfg=aug_cfg,
            codec_prob=0.5,
            use_orig_audio_prob=1.0,
            max_audio_lenght=64600
        )

        # Check that a dictionary of dataset instances was returned
        self.assertEqual(result, {
            "test_dataset1": dataset_instance1,
            "test_dataset2": dataset_instance2
        })


if __name__ == '__main__':
    unittest.main()
