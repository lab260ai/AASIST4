"""
Unit tests for ASVspoof dataset classes.
"""
import unittest
import os
import tempfile
import pandas as pd
from unittest.mock import patch, mock_open

from data.datasets.asvspoof import (
    ASVspoofDatasetMixin,
    ASVspoof2019DatasetTrain,
    ASVspoof5DatasetTrain
)


class TestASVspoofDatasetMixin(unittest.TestCase):
    """Tests for ASVspoofDatasetMixin."""

    def setUp(self):
        """Set up test environment."""
        self.mixin = ASVspoofDatasetMixin()

    @patch('builtins.open', new_callable=mock_open, read_data=(
        "LA_0001 LA_D_1000001 - - bonafide\n"
        "LA_0002 LA_D_1000002 - - spoof\n"
    ))
    def test_parse_protocol_file(self, mock_file):
        """Test parsing protocol file."""
        audio_files, labels = self.mixin._parse_protocol_file(
            'dummy_path.txt', 1, 4
        )

        # Check that the file was opened
        mock_file.assert_called_once_with('dummy_path.txt', 'r')

        # Check that audio files and labels were parsed correctly
        self.assertEqual(audio_files, ['LA_D_1000001', 'LA_D_1000002'])
        self.assertEqual(labels, ['bonafide', 'spoof'])

    @patch('builtins.open', new_callable=mock_open, read_data='')
    def test_parse_protocol_file_empty(self, mock_file):
        """Test parsing empty protocol file."""
        with self.assertRaises(ValueError):
            self.mixin._parse_protocol_file('dummy_path.txt', 1, 4)


class TestASVspoof2019DatasetTrain(unittest.TestCase):
    """Tests for ASVspoof2019DatasetTrain."""

    def setUp(self):
        """Set up test environment."""
        # Patch the _parse_protocol_file method
        self.parse_patcher = patch.object(
            ASVspoofDatasetMixin,
            '_parse_protocol_file',
            return_value=(
                ['LA_T_1000001', 'LA_T_1000002'],
                ['bonafide', 'spoof']
            )
        )
        self.mock_parse = self.parse_patcher.start()

        # Create a temporary directory
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up after tests."""
        self.parse_patcher.stop()

    def test_init(self):
        """Test initialization."""
        dataset = ASVspoof2019DatasetTrain(
            root_dir='/path/to/flac',
            meta_path='/path/to/protocol.txt',
            apply_codec=True,
            codec_prob=0.5
        )

        # Check that _parse_protocol_file was called
        self.mock_parse.assert_called_once_with(
            '/path/to/protocol.txt', 1, 4
        )

        # Check that metadata was created
        self.assertIsInstance(dataset.metadata, pd.DataFrame)
        self.assertEqual(len(dataset.metadata), 2)

        # Check that audio paths were constructed correctly
        expected_paths = [
            os.path.join('/path/to/flac', 'LA_T_1000001.flac'),
            os.path.join('/path/to/flac', 'LA_T_1000002.flac')
        ]
        self.assertEqual(dataset.metadata['audio_path'].tolist(), expected_paths)

        # Check that labels were preserved
        self.assertEqual(dataset.metadata['label'].tolist(), ['bonafide', 'spoof'])

    @patch('os.path.exists', return_value=True)
    @patch('pandas.read_csv')
    def test_create_annots_existing(self, mock_read_csv, mock_exists):
        """Test create_annots with existing annotation file."""
        mock_df = pd.DataFrame({'audio_path': ['a.flac'], 'label': ['bonafide']})
        mock_read_csv.return_value = mock_df

        dataset = ASVspoof2019DatasetTrain(
            root_dir='/path/to/flac',
            meta_path='/path/to/protocol.txt',
            annot='/path/to/annot.csv'
        )

        # Check that read_csv was called
        mock_read_csv.assert_called_once_with('/path/to/annot.csv')

        # Check that _parse_protocol_file was not called
        self.mock_parse.assert_not_called()

        # Check that the metadata is the mock DataFrame - use pandas testing functions
        pd.testing.assert_frame_equal(dataset.metadata, mock_df)

    @patch('pandas.DataFrame.to_csv')
    def test_create_annots_save(self, mock_to_csv):
        """Test create_annots with save=True."""
        dataset = ASVspoof2019DatasetTrain(
            root_dir='/path/to/flac',
            meta_path='/path/to/protocol.txt',
            save_annot=True
        )

        # Check that to_csv was called
        mock_to_csv.assert_called_once_with(
            'metadatas/asvspoof2019_train.csv', sep=",", index=False
        )


class TestASVspoof5DatasetTrain(unittest.TestCase):
    """Tests for ASVspoof5DatasetTrain."""

    def setUp(self):
        """Set up test environment."""
        # Patch the _parse_protocol_file method
        self.parse_patcher = patch.object(
            ASVspoofDatasetMixin,
            '_parse_protocol_file',
            return_value=(
                ['LA_T_5000001', 'LA_T_5000002'],
                ['bonafide', 'spoof']
            )
        )
        self.mock_parse = self.parse_patcher.start()

    def tearDown(self):
        """Clean up after tests."""
        self.parse_patcher.stop()

    def test_init(self):
        """Test initialization."""
        dataset = ASVspoof5DatasetTrain(
            root_dir='/path/to/flac',
            meta_path='/path/to/protocol.txt'
        )

        # Check that _parse_protocol_file was called with correct indices
        self.mock_parse.assert_called_once_with(
            '/path/to/protocol.txt', 1, 5  # Note the different label index
        )


if __name__ == '__main__':
    unittest.main()
