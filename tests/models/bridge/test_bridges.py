"""Tests for the bridge layers."""

import unittest
import torch
import os
import sys

# Add the root directory to the path so we can import the AASIST3.1 package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from models.bridge import LinearBridge, MLPBridge


class TestLinearBridge(unittest.TestCase):
    """Tests for the LinearBridge class."""

    def test_initialization(self):
        """Test that the LinearBridge can be initialized."""
        # Initialize the bridge
        bridge = LinearBridge(
            input_dim=512,
            output_dim=256
        )

        # Check the attributes
        self.assertEqual(bridge.input_dim, 512)
        self.assertEqual(bridge.output_dim, 256)

        # Check the model architecture
        self.assertIsInstance(bridge.linear, torch.nn.Linear)
        self.assertEqual(bridge.linear.in_features, 512)
        self.assertEqual(bridge.linear.out_features, 256)

    def test_forward(self):
        """Test the forward pass of the LinearBridge."""
        # Initialize the bridge
        bridge = LinearBridge(
            input_dim=512,
            output_dim=256
        )

        # Test forward pass with 2D input (batch_size, input_dim)
        input_tensor = torch.randn(8, 512)
        output = bridge(input_tensor)

        # Check that the output has the expected shape
        self.assertEqual(output.shape, (8, 256))

        # Test forward pass with 3D input (batch_size, sequence_length, input_dim)
        input_tensor = torch.randn(8, 100, 512)
        output = bridge(input_tensor)

        # Check that the output has the expected shape
        self.assertEqual(output.shape, (8, 100, 256))


class TestMLPBridge(unittest.TestCase):
    """Tests for the MLPBridge class."""

    def test_initialization(self):
        """Test that the MLPBridge can be initialized with default values."""
        # Initialize the bridge
        bridge = MLPBridge(
            input_dim=512,
            output_dim=256
        )

        # Check the attributes
        self.assertEqual(bridge.input_dim, 512)
        self.assertEqual(bridge.output_dim, 256)
        self.assertEqual(bridge.hidden_dim, 384)  # Default is average of input and output

        # Check the model architecture (MLP with dropout)
        self.assertEqual(len(bridge.mlp), 5)  # Linear, ReLU, Dropout, Linear, Dropout

        # Check the first linear layer
        self.assertIsInstance(bridge.mlp[0], torch.nn.Linear)
        self.assertEqual(bridge.mlp[0].in_features, 512)
        self.assertEqual(bridge.mlp[0].out_features, 384)

        # Check the activation
        self.assertIsInstance(bridge.mlp[1], torch.nn.ReLU)

        # Check the dropout
        self.assertIsInstance(bridge.mlp[2], torch.nn.Dropout)

        # Check the second linear layer
        self.assertIsInstance(bridge.mlp[3], torch.nn.Linear)
        self.assertEqual(bridge.mlp[3].in_features, 384)
        self.assertEqual(bridge.mlp[3].out_features, 256)

        # Check the final dropout
        self.assertIsInstance(bridge.mlp[4], torch.nn.Dropout)

    def test_initialization_with_hidden_dim(self):
        """Test that the MLPBridge can be initialized with a custom hidden_dim."""
        # Initialize the bridge
        bridge = MLPBridge(
            input_dim=512,
            output_dim=256,
            hidden_dim=128
        )

        # Check the attributes
        self.assertEqual(bridge.input_dim, 512)
        self.assertEqual(bridge.output_dim, 256)
        self.assertEqual(bridge.hidden_dim, 128)

        # Check the first linear layer
        self.assertIsInstance(bridge.mlp[0], torch.nn.Linear)
        self.assertEqual(bridge.mlp[0].in_features, 512)
        self.assertEqual(bridge.mlp[0].out_features, 128)

        # Check the second linear layer
        self.assertIsInstance(bridge.mlp[3], torch.nn.Linear)
        self.assertEqual(bridge.mlp[3].in_features, 128)
        self.assertEqual(bridge.mlp[3].out_features, 256)

    def test_forward_2d(self):
        """Test the forward pass of the MLPBridge with 2D input."""
        # Initialize the bridge
        bridge = MLPBridge(
            input_dim=512,
            output_dim=256
        )

        # Test forward pass with 2D input (batch_size, input_dim)
        input_tensor = torch.randn(8, 512)
        output = bridge(input_tensor)

        # Check that the output has the expected shape
        self.assertEqual(output.shape, (8, 256))

    def test_forward_3d(self):
        """Test the forward pass of the MLPBridge with 3D input."""
        # Initialize the bridge
        bridge = MLPBridge(
            input_dim=512,
            output_dim=256
        )

        # Test forward pass with 3D input (batch_size, sequence_length, input_dim)
        input_tensor = torch.randn(8, 100, 512)
        output = bridge(input_tensor)

        # Check that the output has the expected shape
        self.assertEqual(output.shape, (8, 100, 256))


if __name__ == "__main__":
    unittest.main()
