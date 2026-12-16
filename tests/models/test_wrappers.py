"""Tests for the model wrappers."""

import unittest
import torch
import os
import sys
import tempfile
from unittest.mock import patch, MagicMock

# Add the root directory to the path so we can import the AASIST3.1 package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.wrappers import FullModel, EnsembleModel
from models.registry import ModelRegistry


# Create simple mock model classes for testing
class MockSSLEncoder(torch.nn.Module):
    def __init__(self, input_dim=100, output_dim=128):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, output_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        # Handle 3D input (batch_size, seq_len, input_dim)
        if x.dim() == 3:
            batch_size, seq_len, _ = x.shape
            return torch.randn(batch_size, seq_len, self.output_dim, device=x.device)
        # Handle 2D input (batch_size, input_dim)
        else:
            batch_size, _ = x.shape
            return torch.randn(batch_size, self.output_dim, device=x.device)

    def get_config(self):
        return {
            "name": "mock_encoder",
            "params": {
                "input_dim": self.input_dim,
                "output_dim": self.output_dim
            }
        }


class MockBridge(torch.nn.Module):
    def __init__(self, input_dim=128, output_dim=64):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, output_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        # Handle 3D input (batch_size, seq_len, input_dim)
        if x.dim() == 3:
            batch_size, seq_len, _ = x.shape
            return torch.randn(batch_size, seq_len, self.output_dim, device=x.device)
        # Handle 2D input (batch_size, input_dim)
        else:
            batch_size, _ = x.shape
            return torch.randn(batch_size, self.output_dim, device=x.device)

    def get_config(self):
        return {
            "name": "mock_bridge",
            "params": {
                "input_dim": self.input_dim,
                "output_dim": self.output_dim
            }
        }


class MockAASIST(torch.nn.Module):
    def __init__(self, input_size=64, num_classes=2):
        super().__init__()
        self.linear = torch.nn.Linear(input_size, num_classes)
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        # Handle 3D input (batch_size, seq_len, input_dim)
        if x.dim() == 3:
            # Average over the sequence dimension
            x = x.mean(dim=1)

        # Final classification
        return self.linear(x)

    def get_config(self):
        return {
            "name": "mock_aasist",
            "params": {
                "input_size": self.input_size,
                "num_classes": self.num_classes
            }
        }


class TestFullModel(unittest.TestCase):
    """Tests for the FullModel class."""

    def setUp(self):
        """Set up the test environment."""
        # Create mock components
        self.ssl_encoder = MockSSLEncoder(input_dim=100, output_dim=128)
        self.bridge = MockBridge(input_dim=128, output_dim=64)
        self.aasist = MockAASIST(input_size=64, num_classes=2)

        # Create the full model
        self.model = FullModel(
            ssl_encoder=self.ssl_encoder,
            bridge=self.bridge,
            aasist=self.aasist
        )

    def test_forward_2d(self):
        """Test the forward pass with 2D input."""
        # Create a 2D input tensor
        input_tensor = torch.randn(8, 100)

        # Run the forward pass
        output = self.model(input_tensor)

        # Check the output shape
        self.assertEqual(output.shape, (8, 2))

    def test_forward_3d(self):
        """Test the forward pass with 3D input."""
        # Create a 3D input tensor
        input_tensor = torch.randn(8, 50, 100)

        # Run the forward pass
        output = self.model(input_tensor)

        # Check the output shape
        self.assertEqual(output.shape, (8, 2))

    def test_get_component_config(self):
        """Test getting the component configuration."""
        # Get the component configuration
        config = self.model.get_component_config()

        # Check that it contains the expected keys
        self.assertIn("ssl_encoder", config)
        self.assertIn("bridge", config)
        self.assertIn("aasist", config)

        # Check that the configurations match the components
        self.assertEqual(config["ssl_encoder"]["name"], "mock_encoder")
        self.assertEqual(config["bridge"]["name"], "mock_bridge")
        self.assertEqual(config["aasist"]["name"], "mock_aasist")

    @patch('torch.save')
    def test_save_pretrained(self, mock_save):
        """Test saving the model to a checkpoint."""
        # Save the model
        self.model.save_pretrained("dummy_path.pt", metadata={"test": "value"})

        # Check that torch.save was called with the expected arguments
        mock_save.assert_called_once()

        # Extract the saved checkpoint
        saved_checkpoint = mock_save.call_args[0][0]

        # Check that it contains the expected keys
        self.assertIn("config", saved_checkpoint)
        self.assertIn("state_dict", saved_checkpoint)
        self.assertIn("metadata", saved_checkpoint)

        # Check the metadata
        self.assertEqual(saved_checkpoint["metadata"]["test"], "value")

    @patch('torch.load')
    @patch.object(ModelRegistry, 'create_model')
    def test_from_pretrained(self, mock_create_model, mock_load):
        """Test loading the model from a checkpoint."""
        # Create a mock checkpoint
        mock_checkpoint = {
            "config": {
                "ssl_encoder": {"name": "mock_encoder", "params": {}},
                "bridge": {"name": "mock_bridge", "params": {}},
                "aasist": {"name": "mock_aasist", "params": {}}
            },
            "state_dict": {},
            "metadata": {"test": "value"}
        }

        # Set up the mock return values
        mock_load.return_value = mock_checkpoint
        mock_model = MagicMock()
        mock_create_model.return_value = mock_model

        # Load the model
        loaded_model = FullModel.from_pretrained("dummy_path.pt")

        # Check that torch.load was called with the expected arguments
        mock_load.assert_called_once_with("dummy_path.pt", map_location="cpu")

        # Check that create_model was called with the expected arguments
        mock_create_model.assert_called_once_with(mock_checkpoint["config"])

        # Check that load_state_dict was called
        mock_model.load_state_dict.assert_called_once()


class TestEnsembleModel(unittest.TestCase):
    """Tests for the EnsembleModel class."""

    def setUp(self):
        """Set up the test environment."""
        # Create mock full models
        self.model1 = FullModel(
            ssl_encoder=MockSSLEncoder(input_dim=100, output_dim=128),
            bridge=MockBridge(input_dim=128, output_dim=64),
            aasist=MockAASIST(input_size=64, num_classes=2)
        )
        self.model2 = FullModel(
            ssl_encoder=MockSSLEncoder(input_dim=100, output_dim=256),
            bridge=MockBridge(input_dim=256, output_dim=128),
            aasist=MockAASIST(input_size=128, num_classes=2)
        )

        # Create the ensemble model
        self.ensemble = EnsembleModel(
            models=[self.model1, self.model2],
            weights=[0.6, 0.4]
        )

    def test_initialization_with_weights(self):
        """Test initialization with custom weights."""
        # Check that the weights are normalized
        self.assertAlmostEqual(self.ensemble.weights[0], 0.6)
        self.assertAlmostEqual(self.ensemble.weights[1], 0.4)
        self.assertAlmostEqual(sum(self.ensemble.weights), 1.0)

    def test_initialization_without_weights(self):
        """Test initialization without weights."""
        # Create an ensemble without weights
        ensemble = EnsembleModel(models=[self.model1, self.model2])

        # Check that the weights are equal
        self.assertAlmostEqual(ensemble.weights[0], 0.5)
        self.assertAlmostEqual(ensemble.weights[1], 0.5)
        self.assertAlmostEqual(sum(ensemble.weights), 1.0)

    def test_forward(self):
        """Test the forward pass."""
        # Create an input tensor
        input_tensor = torch.randn(8, 100)

        # Run the forward pass
        output = self.ensemble(input_tensor)

        # Check the output shape
        self.assertEqual(output.shape, (8, 2))

    @patch('torch.save')
    def test_save_ensemble(self, mock_save):
        """Test saving the ensemble configuration."""
        # Save the ensemble
        self.ensemble.save_ensemble("dummy_path.pt", metadata={"test": "value"})

        # Check that torch.save was called with the expected arguments
        mock_save.assert_called_once()

        # Extract the saved configuration
        saved_config = mock_save.call_args[0][0]

        # Check that it contains the expected keys
        self.assertIn("weights", saved_config)
        self.assertIn("metadata", saved_config)

        # Check the weights and metadata
        self.assertEqual(saved_config["weights"], self.ensemble.weights)
        self.assertEqual(saved_config["metadata"]["test"], "value")

    @patch('models.wrappers.FullModel.from_pretrained')
    def test_from_pretrained_models(self, mock_from_pretrained):
        """Test creating an ensemble from pretrained models."""
        # Create mock models
        mock_model1 = MagicMock()
        mock_model2 = MagicMock()

        # Set up the mock return values
        mock_from_pretrained.side_effect = [mock_model1, mock_model2]

        # Create the ensemble
        ensemble = EnsembleModel.from_pretrained_models(
            model_paths=["model1.pt", "model2.pt"],
            weights=[0.7, 0.3]
        )

        # Check that from_pretrained was called with the expected arguments
        mock_from_pretrained.assert_any_call("model1.pt")
        mock_from_pretrained.assert_any_call("model2.pt")

        # Check that the ensemble contains the mock models
        self.assertEqual(len(ensemble.models), 2)
        self.assertEqual(ensemble.models[0], mock_model1)
        self.assertEqual(ensemble.models[1], mock_model2)

        # Check the weights
        self.assertAlmostEqual(ensemble.weights[0], 0.7)
        self.assertAlmostEqual(ensemble.weights[1], 0.3)


if __name__ == "__main__":
    unittest.main()
