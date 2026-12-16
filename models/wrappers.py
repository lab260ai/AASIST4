"""Model wrappers for the AASIST3.1 framework.

This module contains wrapper classes that combine different components
of the AASIST3.1 framework into complete models.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Union

from models.registry import ModelRegistry


class Identity(nn.Module):
    """A simple identity module that returns the input tensor."""
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class FeatureSpecAugment(nn.Module):
    """Time and feature masking for SSL feature maps shaped (batch, time, channels)."""

    def __init__(self, time_mask_prob=0.2, time_mask_max_fraction=0.1,
                 feature_mask_prob=0.2, feature_mask_max_fraction=0.1):
        super().__init__()
        for name, value in (("time_mask_prob", time_mask_prob),
                            ("time_mask_max_fraction", time_mask_max_fraction),
                            ("feature_mask_prob", feature_mask_prob),
                            ("feature_mask_max_fraction", feature_mask_max_fraction)):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        self.time_mask_prob = float(time_mask_prob)
        self.time_mask_max_fraction = float(time_mask_max_fraction)
        self.feature_mask_prob = float(feature_mask_prob)
        self.feature_mask_max_fraction = float(feature_mask_max_fraction)

    @staticmethod
    def _mask_axis(features, axis, probability, max_fraction):
        batch_size = features.shape[0]
        size = features.shape[axis]
        max_width = min(size, max(1, round(size * max_fraction)))
        widths = torch.randint(1, max_width + 1, (batch_size,), device=features.device)
        starts = (
            torch.rand(batch_size, device=features.device)
            * (size - widths + 1)
        ).to(torch.long)
        enabled = torch.rand(batch_size, device=features.device) < probability
        positions = torch.arange(size, device=features.device).unsqueeze(0)
        mask = enabled.unsqueeze(1) & (positions >= starts.unsqueeze(1))
        mask &= positions < (starts + widths).unsqueeze(1)
        if axis == 1:
            mask = mask.unsqueeze(2)
        else:
            mask = mask.unsqueeze(1)
        return features.masked_fill(mask, 0)

    def forward(self, features):
        if not self.training:
            return features
        if features.ndim != 3:
            raise ValueError(f"FeatureSpecAugment expects (batch, time, channels), got {features.shape}")
        output = features
        if self.time_mask_max_fraction > 0 and self.time_mask_prob > 0:
            output = self._mask_axis(
                output, axis=1, probability=self.time_mask_prob,
                max_fraction=self.time_mask_max_fraction,
            )
        if self.feature_mask_max_fraction > 0 and self.feature_mask_prob > 0:
            output = self._mask_axis(
                output, axis=2, probability=self.feature_mask_prob,
                max_fraction=self.feature_mask_max_fraction,
            )
        return output


class FullModel(nn.Module):
    """A full model that combines an SSL encoder, a bridge, and an AASIST model.

    This class wraps the three main components of the AASIST3.1 framework:
    1. SSL Encoder: Extracts features from raw audio input (e.g., WavLM, Wav2Vec2)
    2. Bridge: Adapts the output of the SSL encoder to the input of the AASIST model
    3. AASIST: The final classifier that makes spoofing detection decisions

    The forward pass flows from SSL encoder -> bridge -> AASIST.
    """

    def __init__(
        self,
        ssl_encoder: nn.Module,
        bridge: nn.Module,
        aasist: nn.Module,
        feature_augmentation: Optional[Dict[str, Any]] = None
    ):
        """Initialize the FullModel.

        Args:
            ssl_encoder: The SSL encoder module
            bridge: The bridge module
            aasist: The AASIST classifier module
        """
        super().__init__()
        self.ssl_encoder = ssl_encoder
        self.bridge = bridge
        self.aasist = aasist
        self.feature_augmentation_config = feature_augmentation
        self.feature_augmentor = (
            FeatureSpecAugment(**feature_augmentation)
            if feature_augmentation is not None else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the full model.

        Args:
            x: Input tensor of shape (batch_size, sequence_length) or
               (batch_size, sequence_length, channels)

        Returns:
            Tensor of shape (batch_size, num_classes) containing class logits
        """
        # Extract features using the SSL encoder
        features = self.ssl_encoder(x)
        features = self.feature_augmentor(features)
        # Pass through the bridge layer
        bridged_features = self.bridge(features)
        # Get final predictions from the AASIST model
        output = self.aasist(bridged_features)

        return output

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and hasattr(self, 'ssl_training_summary'):
            from models.ssl_training import apply_ssl_training_modes
            apply_ssl_training_modes(self)
        return self

    @property
    def device(self) -> torch.device:
        """Get the device of the model."""
        return next(self.parameters()).device

    def get_component_config(self) -> Dict[str, Dict[str, Any]]:
        """Get the configuration of the model components.

        Returns:
            Dictionary containing the configuration of the model components
        """
        # Get component configurations if they have a get_config method
        ssl_config = getattr(self.ssl_encoder, "get_config", lambda: {})()
        bridge_config = getattr(self.bridge, "get_config", lambda: {})()
        aasist_config = getattr(self.aasist, "get_config", lambda: {})()

        return {
            "ssl_encoder": ssl_config,
            "bridge": bridge_config,
            "aasist": aasist_config
        }

    def count_parameters(self, trainable_only: bool = False) -> Dict[str, int]:
        """Count the number of parameters in the model and its components.

        Args:
            trainable_only: If True, count only trainable parameters. If False, count all parameters.

        Returns:
            Dictionary with the following keys:
                - "total": Total number of parameters in the entire model
                - "ssl_encoder": Number of parameters in the SSL encoder
                - "bridge": Number of parameters in the bridge
                - "aasist": Number of parameters in the AASIST model
        """
        def count_params(module: nn.Module) -> int:
            """Count parameters in a module."""
            if trainable_only:
                return sum(p.numel() for p in module.parameters() if p.requires_grad)
            else:
                return sum(p.numel() for p in module.parameters())

        ssl_params = count_params(self.ssl_encoder)
        bridge_params = count_params(self.bridge)
        aasist_params = count_params(self.aasist)
        total_params = ssl_params + bridge_params + aasist_params

        return {
            "total": total_params,
            "ssl_encoder": ssl_params,
            "bridge": bridge_params,
            "aasist": aasist_params
        }

    @classmethod
    def from_config(cls, config: Dict[str, Dict[str, Any]]) -> "FullModel":
        """Create a FullModel from a configuration dictionary.

        Args:
            config: A dictionary containing the configuration for each component
                   with the following structure:
                   {
                       "ssl_encoder": {
                           "name": "encoder_name",
                           "params": {...}
                       },
                       "bridge": {
                           "name": "bridge_name",
                           "params": {...}
                       },
                       "aasist": {
                           "name": "aasist_name",
                           "params": {...}
                       }
                   }

        Returns:
            A FullModel instance with the specified components
        """
        return ModelRegistry.create_model(config)

    @classmethod
    def from_pretrained(cls, model_path: str) -> "FullModel":
        """Load a pretrained FullModel from a checkpoint.

        Args:
            model_path: Path to the model checkpoint

        Returns:
            A FullModel instance loaded from the checkpoint
        """
        # Load the checkpoint
        checkpoint = torch.load(model_path, map_location="cpu")

        # Create the model from the configuration
        model = cls.from_config(checkpoint["config"])

        # Load the state dict
        model.load_state_dict(checkpoint["state_dict"])

        return model

    def save_pretrained(self, save_path: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Save the model to a checkpoint file.

        Args:
            save_path: Path to save the model checkpoint
            metadata: Optional dictionary with additional metadata to save
        """
        # Get the configuration
        config = self.get_component_config()

        # Create the checkpoint dictionary
        checkpoint = {
            "config": config,
            "state_dict": self.state_dict(),
            "metadata": metadata or {}
        }

        # Save the checkpoint
        torch.save(checkpoint, save_path)
