"""Tests for the KANAASIST models."""

import unittest
import torch
import os
import sys

# Add the root directory to the path so we can import the AASIST3.1 package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from models.kan_aasist import KANAASIST
from models.kan_aasist.encoder import Encoder, Res2NetEncoder


class TestKANAASIST(unittest.TestCase):
    """Tests for the KANAASIST class."""

    def test_initialization(self):
        """Test that the KANAASIST can be initialized with default values."""
        # Initialize the model
        model = KANAASIST(size=200)

        # Check that d_args was set to default values
        self.assertIsNotNone(model.d_args)
        self.assertEqual(model.d_args["architecture"], "AASIST")
        self.assertEqual(model.d_args["nb_samp"], 64600)
        self.assertEqual(model.d_args["filts"], [512, [1, 32], [32, 32], [32, 64], [64, 64]])
        self.assertEqual(model.d_args["gat_dims"], [64, 32])

        # Check the model architecture components
        self.assertIsNotNone(model.drop)
        self.assertIsNotNone(model.drop_way)
        self.assertIsNotNone(model.attention)
        self.assertIsNotNone(model.enc)
        self.assertIsNotNone(model.pos_S)
        self.assertIsNotNone(model.GAT_layer_S)
        self.assertIsNotNone(model.GAT_layer_T)
        self.assertIsNotNone(model.branch1)
        self.assertIsNotNone(model.branch2)
        self.assertIsNotNone(model.branch3)
        self.assertIsNotNone(model.branch4)
        self.assertIsNotNone(model.pool_S)
        self.assertIsNotNone(model.pool_T)
        self.assertIsNotNone(model.out_layer)

    def test_initialization_with_custom_args(self):
        """Test that the KANAASIST can be initialized with custom d_args."""
        # Create custom d_args
        d_args = {
            "architecture": "AASIST",
            "nb_samp": 64600,
            "filts": [512, [1, 32], [32, 32], [32, 64], [64, 64]],
            "gat_dims": [64, 32],
            "pool_ratios": [0.5, 0.5, 0.5, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0]
        }

        # Initialize the model
        model = KANAASIST(d_args=d_args, size=200, n_frames=400)

        # Check the attributes
        self.assertEqual(model.d_args, d_args)

        # Check specific configured attributes
        self.assertEqual(model.d_args["nb_samp"], 64600)
        self.assertEqual(model.d_args["filts"], [512, [1, 32], [32, 32], [32, 64], [64, 64]])
        self.assertEqual(model.d_args["gat_dims"], [64, 32])
        self.assertEqual(model.d_args["pool_ratios"], [0.5, 0.5, 0.5, 0.5])
        self.assertEqual(model.d_args["temperatures"], [2.0, 2.0, 100.0, 100.0])

    def test_forward(self):
        """Test the forward pass of the KANAASIST."""
        # Initialize the model with a smaller size for faster testing
        model = KANAASIST(size=200,)

        # Test forward pass with 3D input (batch_size, sequence_length, channels)
        input_tensor = torch.randn(2, 400, 512)
        output = model(input_tensor)

        # Check that the output has the expected shape (batch_size, num_classes)
        self.assertEqual(output.shape, (2, 2))  # 2 classes by default

def test_encoder_and_res2netencoder_output_shape():
    # Example filts as used in configs
    filts = [
        512,  # not used directly, just for config compatibility
        [1, 32],
        [32, 32],
        [32, 64],
        [64, 64]
    ]
    batch_size = 2
    seq_len = 400
    channels = 128
    x = torch.randn(batch_size, seq_len, channels)
    enc = Encoder(filts)
    res2enc = Res2NetEncoder(filts)
    out1 = enc(x)
    out2 = res2enc(x)
    assert out1.shape == out2.shape, f"Shapes differ: {out1.shape} vs {out2.shape}"


if __name__ == "__main__":
    test_encoder_and_res2netencoder_output_shape()
