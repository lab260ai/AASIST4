"""Tests for the ModelRegistry class."""

import unittest
import torch
import torch.nn as nn
import os
import sys

# Add the root directory to the path so we can import the AASIST3.1 package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from models.registry import ModelRegistry


# Create test classes for registration
class TestSSLEncoder(nn.Module):
    def __init__(self, input_dim=100, output_dim=128):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        return self.linear(x)


class TestBridge(nn.Module):
    def __init__(self, input_dim=128, output_dim=64):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        return self.linear(x)


class TestAASIST(nn.Module):
    def __init__(self, d_args=None, size=100):
        super().__init__()
        self.linear = nn.Linear(64, 2)
        self.d_args = d_args or {}
        self.size = size

    def forward(self, x):
        return self.linear(x)


class TestModelRegistry(unittest.TestCase):
    """Tests for the ModelRegistry class."""

    def setUp(self):
        """Set up the test environment."""
        # Clear the registry before each test
        ModelRegistry._ssl_encoders = {}
        ModelRegistry._bridges = {}
        ModelRegistry._aasist_models = {}

    def test_register_ssl_encoder(self):
        """Test registering an SSL encoder."""
        # Register the test encoder
        @ModelRegistry.register_ssl_encoder("test_encoder")
        class RegisteredSSLEncoder(TestSSLEncoder):
            pass

        # Check if it's in the registry
        self.assertIn("test_encoder", ModelRegistry._ssl_encoders)

        # Get the class from the registry
        encoder_class = ModelRegistry.get_ssl_encoder("test_encoder")
        self.assertEqual(encoder_class, RegisteredSSLEncoder)

        # Create an instance of the class
        encoder = encoder_class(input_dim=100, output_dim=128)
        self.assertIsInstance(encoder, RegisteredSSLEncoder)

        # Test forward pass
        input_tensor = torch.randn(2, 100)
        output = encoder(input_tensor)
        self.assertEqual(output.shape, (2, 128))

    def test_register_bridge(self):
        """Test registering a bridge."""
        # Register the test bridge
        @ModelRegistry.register_bridge("test_bridge")
        class RegisteredBridge(TestBridge):
            pass

        # Check if it's in the registry
        self.assertIn("test_bridge", ModelRegistry._bridges)

        # Get the class from the registry
        bridge_class = ModelRegistry.get_bridge("test_bridge")
        self.assertEqual(bridge_class, RegisteredBridge)

        # Create an instance of the class
        bridge = bridge_class(input_dim=128, output_dim=64)
        self.assertIsInstance(bridge, RegisteredBridge)

        # Test forward pass
        input_tensor = torch.randn(2, 128)
        output = bridge(input_tensor)
        self.assertEqual(output.shape, (2, 64))

    def test_register_aasist(self):
        """Test registering an AASIST model."""
        # Register the test AASIST
        @ModelRegistry.register_aasist("test_aasist")
        class RegisteredAASIST(TestAASIST):
            pass

        # Check if it's in the registry
        self.assertIn("test_aasist", ModelRegistry._aasist_models)

        # Get the class from the registry
        aasist_class = ModelRegistry.get_aasist("test_aasist")
        self.assertEqual(aasist_class, RegisteredAASIST)

        # Create an instance of the class
        aasist = aasist_class(d_args={"test": "value"}, size=200)
        self.assertIsInstance(aasist, RegisteredAASIST)

        # Test forward pass
        input_tensor = torch.randn(2, 64)
        output = aasist(input_tensor)
        self.assertEqual(output.shape, (2, 2))

    def test_duplicate_registration(self):
        """Test that duplicate registration raises a ValueError."""
        # Register the test encoder
        @ModelRegistry.register_ssl_encoder("duplicate_encoder")
        class RegisteredSSLEncoder1(TestSSLEncoder):
            pass

        # Try to register another encoder with the same name
        with self.assertRaises(ValueError):
            @ModelRegistry.register_ssl_encoder("duplicate_encoder")
            class RegisteredSSLEncoder2(TestSSLEncoder):
                pass

    def test_nonexistent_component(self):
        """Test that getting a nonexistent component raises a ValueError."""
        with self.assertRaises(ValueError):
            ModelRegistry.get_ssl_encoder("nonexistent_encoder")

        with self.assertRaises(ValueError):
            ModelRegistry.get_bridge("nonexistent_bridge")

        with self.assertRaises(ValueError):
            ModelRegistry.get_aasist("nonexistent_aasist")

    def test_list_components(self):
        """Test listing registered components."""
        # Register some components
        @ModelRegistry.register_ssl_encoder("test_encoder1")
        class RegisteredSSLEncoder1(TestSSLEncoder):
            pass

        @ModelRegistry.register_ssl_encoder("test_encoder2")
        class RegisteredSSLEncoder2(TestSSLEncoder):
            pass

        @ModelRegistry.register_bridge("test_bridge")
        class RegisteredBridge(TestBridge):
            pass

        @ModelRegistry.register_aasist("test_aasist")
        class RegisteredAASIST(TestAASIST):
            pass

        # Check the list methods
        self.assertIn("test_encoder1", ModelRegistry.list_ssl_encoders())
        self.assertIn("test_encoder2", ModelRegistry.list_ssl_encoders())
        self.assertEqual(len(ModelRegistry.list_ssl_encoders()), 2)

        self.assertIn("test_bridge", ModelRegistry.list_bridges())
        self.assertEqual(len(ModelRegistry.list_bridges()), 1)

        self.assertIn("test_aasist", ModelRegistry.list_aasist_models())
        self.assertEqual(len(ModelRegistry.list_aasist_models()), 1)

    def test_create_model(self):
        """Test creating a model from a configuration."""
        # Register components
        @ModelRegistry.register_ssl_encoder("test_encoder")
        class RegisteredSSLEncoder(TestSSLEncoder):
            pass

        @ModelRegistry.register_bridge("test_bridge")
        class RegisteredBridge(TestBridge):
            pass

        @ModelRegistry.register_aasist("test_aasist")
        class RegisteredAASIST(TestAASIST):
            pass

        # Create a configuration
        config = {
            "ssl_encoder": {
                "name": "test_encoder",
                "params": {
                    "input_dim": 100,
                    "output_dim": 128
                }
            },
            "bridge": {
                "name": "test_bridge",
                "params": {
                    "input_dim": 128,
                    "output_dim": 64
                }
            },
            "aasist": {
                "name": "test_aasist",
                "params": {
                    "d_args": {"test": "value"},
                    "size": 200
                }
            }
        }

        # Create the model
        model = ModelRegistry.create_model(config)

        # Check the model components
        self.assertIsInstance(model.ssl_encoder, RegisteredSSLEncoder)
        self.assertIsInstance(model.bridge, RegisteredBridge)
        self.assertIsInstance(model.aasist, RegisteredAASIST)

        # Test the forward pass
        input_tensor = torch.randn(2, 100)
        output = model(input_tensor)
        self.assertEqual(output.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
