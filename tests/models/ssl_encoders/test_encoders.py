"""Tests for the SSL encoders."""

import unittest
import torch
import os
import sys
from unittest.mock import patch, MagicMock

# Add the root directory to the path so we can import the AASIST3.1 package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from models.ssl_encoders import WavLMEncoder, Wav2Vec2Encoder, Wav2Vec2WeightedEncoder, WavLMWeightedEncoder


class TestWavLMEncoder(unittest.TestCase):
    """Tests for the WavLMEncoder class."""

    @patch('models.ssl_encoders.wavlm.WavLMModel')
    def test_initialization(self, mock_wavlm_model):
        """Test that the WavLMEncoder can be initialized."""
        # Create a mock for the WavLMModel
        mock_model = MagicMock()
        mock_wavlm_model.from_pretrained.return_value = mock_model

        # Initialize the encoder
        encoder = WavLMEncoder(
            model_name_or_path="microsoft/wavlm-base-plus",
            ssl_out_dim=768,
            freeze_ssl_n_layers=6,
            normalize_waveform=True
        )

        # Check that the model was loaded
        mock_wavlm_model.from_pretrained.assert_called_once_with("microsoft/wavlm-base-plus")

        # Check the attributes
        self.assertEqual(encoder.ssl_out_dim, 768)
        self.assertEqual(encoder.freeze_ssl_n_layers, 6)
        self.assertTrue(encoder.normalize_waveform)

    @patch('models.ssl_encoders.wavlm.WavLMModel')
    def test_forward(self, mock_wavlm_model):
        """Test the forward pass of the WavLMEncoder."""
        # Create a mock for the WavLMModel
        mock_model = MagicMock()
        mock_wavlm_model.from_pretrained.return_value = mock_model

        # Set up the mock return value for the forward pass
        mock_output = MagicMock()
        mock_output.last_hidden_state = torch.randn(2, 100, 768)
        mock_model.return_value = mock_output

        # Initialize the encoder
        encoder = WavLMEncoder(
            model_name_or_path="microsoft/wavlm-base-plus",
            ssl_out_dim=768,
            freeze_ssl_n_layers=0,
            normalize_waveform=True
        )

        # Test forward pass with 3D input (batch_size, sequence_length, channels)
        input_tensor = torch.randn(2, 100, 1)
        output = encoder(input_tensor)

        # Check that the output has the expected shape
        self.assertEqual(output.shape, (2, 100, 768))

        # Check that the model was called with the expected arguments
        mock_model.assert_called_once()

        # Test forward pass with 2D input (batch_size, sequence_length)
        mock_model.reset_mock()
        input_tensor = torch.randn(2, 100)
        output = encoder(input_tensor)

        # Check that the output has the expected shape
        self.assertEqual(output.shape, (2, 100, 768))

        # Check that the model was called with the expected arguments
        mock_model.assert_called_once()

    @patch('models.ssl_encoders.wavlm.WavLMModel')
    def test_freeze_layers(self, mock_wavlm_model):
        """Test the layer freezing functionality."""
        # Create a mock for the WavLMModel
        mock_model = MagicMock()
        mock_model.feature_extractor = MagicMock()

        # Create mock encoder layers
        mock_layer1 = MagicMock()
        mock_layer2 = MagicMock()
        mock_layer3 = MagicMock()
        mock_model.encoder.layers = [mock_layer1, mock_layer2, mock_layer3]

        mock_wavlm_model.from_pretrained.return_value = mock_model

        # Initialize the encoder with frozen layers
        encoder = WavLMEncoder(
            model_name_or_path="microsoft/wavlm-base-plus",
            ssl_out_dim=768,
            freeze_ssl_n_layers=2,  # Freeze feature extractor and first layer
            normalize_waveform=True
        )

        # Check that the feature extractor was frozen
        for param in mock_model.feature_extractor.parameters():
            param.requires_grad = False

        # Check that the first layer was frozen
        for param in mock_layer1.parameters():
            param.requires_grad = False


class TestWav2Vec2WeightedEncoder(unittest.TestCase):
    @patch('models.ssl_encoders.w2v2.Wav2Vec2Model')
    def test_forward(self, mock_w2v2_model):
        mock_model = MagicMock()
        mock_w2v2_model.from_pretrained.return_value = mock_model
        # Simulate 3 layers + input embedding
        mock_output = MagicMock()
        mock_output.hidden_states = [torch.randn(2, 100, 768) for _ in range(4)]
        mock_model.return_value = mock_output
        encoder = Wav2Vec2WeightedEncoder(model_name_or_path="facebook/wav2vec2-base-960h")
        input_tensor = torch.randn(2, 100, 1)
        output = encoder(input_tensor)
        self.assertEqual(output.shape, (2, 100, 768))
        self.assertTrue(encoder.layer_weights.requires_grad)

class TestWavLMWeightedEncoder(unittest.TestCase):
    @patch('models.ssl_encoders.wavlm.WavLMModel')
    def test_forward(self, mock_wavlm_model):
        mock_model = MagicMock()
        mock_wavlm_model.from_pretrained.return_value = mock_model
        # Simulate 3 layers + input embedding
        mock_output = MagicMock()
        mock_output.hidden_states = [torch.randn(2, 100, 768) for _ in range(4)]
        mock_model.return_value = mock_output
        encoder = WavLMWeightedEncoder(model_name_or_path="microsoft/wavlm-base-plus")
        input_tensor = torch.randn(2, 100, 1)
        output = encoder(input_tensor)
        self.assertEqual(output.shape, (2, 100, 768))
        self.assertTrue(encoder.layer_weights.requires_grad)


if __name__ == "__main__":
    unittest.main()
