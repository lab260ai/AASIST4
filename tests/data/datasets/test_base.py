"""
Unit tests for the base dataset classes.
"""
import unittest
import pandas as pd
import torch
from unittest.mock import patch, MagicMock

from data.datasets.base import BaseTrainDataset, FusedTrainDataset


class TestBaseTrainDataset(unittest.TestCase):
    """Tests for BaseTrainDataset."""

    def setUp(self):
        """Set up test environment."""
        # Create a concrete implementation of BaseTrainDataset for testing
        class ConcreteDataset(BaseTrainDataset):
            def create_annots(self, *args, **kwargs):
                # Create a simple metadata DataFrame
                return pd.DataFrame({
                    'audio_path': ['file1.wav', 'file2.wav'],
                    'label': [0, 1]
                })

            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                # Initialize metadata explicitly
                self.metadata = self.create_annots()

        self.dataset_class = ConcreteDataset

    def test_init(self):
        """Test initialization."""
        dataset = self.dataset_class()
        self.assertEqual(dataset.max_audio_length, 64000)
        self.assertEqual(dataset.sr, 16000)
        self.assertFalse(dataset.apply_codec)
        self.assertFalse(dataset.apply_augs)

    def test_len(self):
        """Test __len__ method."""
        dataset = self.dataset_class()
        self.assertEqual(len(dataset), 2)

    @patch('torchaudio.load')
    @patch('torchaudio.functional.preemphasis')
    def test_getitem(self, mock_preemphasis, mock_load):
        """Test __getitem__ method."""
        # Mock torchaudio.load to return a tensor
        mock_load.return_value = (torch.ones(1, 1000), 16000)
        mock_preemphasis.return_value = torch.ones(1000)

        dataset = self.dataset_class()
        audio, label = dataset[0]

        # Check that audio is a tensor and label is an int
        self.assertIsInstance(audio, torch.Tensor)
        self.assertEqual(label, 0)

        # Check that torchaudio.load was called with the correct path
        mock_load.assert_called_once_with('file1.wav')

    def test_create_annots_abstract(self):
        """Test that create_annots is abstract in the base class."""
        with self.assertRaises(NotImplementedError):
            BaseTrainDataset().create_annots()


class TestFusedTrainDataset(unittest.TestCase):
    """Tests for FusedTrainDataset."""

    def setUp(self):
        """Set up test environment."""
        # Create mock datasets
        self.dataset1 = MagicMock()
        self.dataset1.__len__.return_value = 3
        self.dataset1.__getitem__.side_effect = lambda idx: (torch.ones(1000), 0)

        self.dataset2 = MagicMock()
        self.dataset2.__len__.return_value = 2
        self.dataset2.__getitem__.side_effect = lambda idx: (torch.zeros(1000), 1)

    def test_init(self):
        """Test initialization."""
        fused_dataset = FusedTrainDataset([self.dataset1, self.dataset2])
        self.assertEqual(len(fused_dataset.datasets), 2)
        self.assertEqual(fused_dataset.cum_len, [3, 5])

    def test_len(self):
        """Test __len__ method."""
        fused_dataset = FusedTrainDataset([self.dataset1, self.dataset2])
        self.assertEqual(len(fused_dataset), 5)

    def test_getitem(self):
        """Test __getitem__ method."""
        fused_dataset = FusedTrainDataset([self.dataset1, self.dataset2])

        # Get item from first dataset
        audio1, label1 = fused_dataset[1]
        self.assertEqual(label1, 0)
        self.dataset1.__getitem__.assert_called_with(1)

        # Get item from second dataset
        audio2, label2 = fused_dataset[3]
        self.assertEqual(label2, 1)
        self.dataset2.__getitem__.assert_called_with(0)


if __name__ == '__main__':
    unittest.main()
