"""Tests for the model wrappers."""

import unittest
import torch
import os
import sys
from unittest.mock import patch, MagicMock

# Add the root directory to the path so we can import the AASIST3.1 package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from models.wrappers import FullModel


class TestFullModel(unittest.TestCase):
    """Tests for the FullModel class."""

    def setUp(self):
        """Set up test fixtures."""
        # Create mock components
        self.mock_ssl_encoder = MagicMock()
        self.mock_bridge = MagicMock()
        self.mock_aasist = MagicMock()

        # Configure the forward passes
        self.mock_ssl_encoder.return_value = torch.randn(2, 100, 768)
        self.mock_bridge.return_value = torch.randn(2, 100, 128)
        self.mock_aasist.return_value = torch.randn(2, 2)  # Binary classification output

        # Create the model
        self.model = FullModel(
            ssl_encoder=self.mock_ssl_encoder,
            bridge=self.mock_bridge,
            aasist=self.mock_aasist
        )

    def test_initialization(self):
        """Test model initialization."""
        self.assertEqual(self.model.ssl_encoder, self.mock_ssl_encoder)
        self.assertEqual(self.model.bridge, self.mock_bridge)
        self.assertEqual(self.model.aasist, self.mock_aasist)

    def test_forward(self):
        """Test the forward pass."""
        # Create input tensor
        input_tensor = torch.randn(2, 100)

        # Forward pass
        output = self.model(input_tensor)

        # Check that each component was called once
        self.mock_ssl_encoder.assert_called_once_with(input_tensor)
        self.mock_bridge.assert_called_once()
        self.mock_aasist.assert_called_once()

        # Check output shape
        self.assertEqual(output.shape, (2, 2))

    @patch("torch.save")
    def test_save_pretrained(self, mock_save):
        """Test saving the model."""
        # Configure component get_config methods
        self.mock_ssl_encoder.get_config = MagicMock(return_value={"name": "wavlm"})
        self.mock_bridge.get_config = MagicMock(return_value={"name": "linear"})
        self.mock_aasist.get_config = MagicMock(return_value={"name": "simple_aasist"})

        # Save the model
        self.model.save_pretrained("model.pt", metadata={"test": "value"})

        # Check that torch.save was called
        mock_save.assert_called_once()

        # Check the saved content
        args, _ = mock_save.call_args
        checkpoint = args[0]

        self.assertIn("config", checkpoint)
        self.assertIn("state_dict", checkpoint)
        self.assertIn("metadata", checkpoint)

        self.assertEqual(checkpoint["config"]["ssl_encoder"], {"name": "wavlm"})
        self.assertEqual(checkpoint["config"]["bridge"], {"name": "linear"})
        self.assertEqual(checkpoint["config"]["aasist"], {"name": "simple_aasist"})

        self.assertEqual(checkpoint["metadata"], {"test": "value"})

    @patch("torch.load")
    @patch("models.registry.ModelRegistry.create_model")
    def test_from_pretrained(self, mock_create_model, mock_load):
        """Test loading a model from a checkpoint."""
        # Create a mock model
        mock_model = MagicMock()
        mock_create_model.return_value = mock_model

        # Configure mock_load to return a checkpoint
        mock_load.return_value = {
            "config": {"model_config": "test"},
            "state_dict": {"state": "dict"},
            "metadata": {"test": "value"}
        }

        # Load the model
        model = FullModel.from_pretrained("model.pt")

        # Check that torch.load was called
        mock_load.assert_called_once_with("model.pt", map_location="cpu")

        # Check that create_model was called with the config
        mock_create_model.assert_called_once_with({"model_config": "test"})

        # Check that load_state_dict was called on the model
        mock_model.load_state_dict.assert_called_once_with({"state": "dict"})

        # Check the returned model
        self.assertEqual(model, mock_model)

    @patch("models.registry.ModelRegistry.create_model")
    def test_from_config(self, mock_create_model):
        """Test creating a model from a configuration."""
        # Create a mock model
        mock_model = MagicMock()
        mock_create_model.return_value = mock_model

        # Create a config
        config = {
            "ssl_encoder": {"name": "wavlm", "params": {}},
            "bridge": {"name": "linear", "params": {}},
            "aasist": {"name": "simple_aasist", "params": {}}
        }

        # Create the model
        model = FullModel.from_config(config)

        # Check that create_model was called with the config
        mock_create_model.assert_called_once_with(config)

        # Check the returned model
        self.assertEqual(model, mock_model)


if __name__ == "__main__":
    unittest.main()
