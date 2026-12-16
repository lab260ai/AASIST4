"""Linear bridge module for AASIST3.1."""

import torch
import torch.nn as nn

from ..registry import ModelRegistry


@ModelRegistry.register_bridge("linear")
class LinearBridge(nn.Module):
    """Simple linear bridge between SSL encoder and AASIST model."""

    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.0):
        """Initialize the linear bridge.

        Args:
            input_dim: The input dimension from the SSL encoder.
            output_dim: The output dimension for the AASIST model.
            dropout: Dropout probability to apply after the linear layer.
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.linear = nn.Linear(input_dim, output_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        """Forward pass through the bridge.

        Args:
            x: The input tensor from the SSL encoder.

        Returns:
            The transformed tensor for the AASIST model.
        """
        x = self.linear(x)
        x = self.dropout(x)
        return x
