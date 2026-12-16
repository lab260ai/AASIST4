"""WavLM encoder implementation for AASIST3.1."""

import torch
import torch.nn as nn
from transformers import WavLMModel

from ..registry import ModelRegistry


@ModelRegistry.register_ssl_encoder("wavlm")
class WavLMEncoder(nn.Module):
    """SSL encoder based on Hugging Face's WavLM model."""

    def __init__(self,
                 model_name_or_path: str = "microsoft/wavlm-base-plus",
                 ssl_out_dim: int = 768,
                 use_ssl_n_layers: int = None,
                 freeze_ssl_n_layers: int = 0,
                 output_attentions: bool = False,
                 output_hidden_states: bool = False,
                 normalize_waveform: bool = True):
        """Initialize the WavLM encoder.

        Args:
            model_name_or_path: HuggingFace model name or path to local model.
            ssl_out_dim: Output dimension of the WavLM encoder.
            use_ssl_n_layers: Number of WavLM layers to use. If None, use all layers.
            freeze_ssl_n_layers: Number of WavLM layers to freeze during training.
            output_attentions: Whether to output attentions.
            output_hidden_states: Whether to output hidden states.
            normalize_waveform: Whether to normalize the waveform input.
        """
        super().__init__()

        self.model_name_or_path = model_name_or_path
        self.ssl_out_dim = ssl_out_dim
        self.use_ssl_n_layers = use_ssl_n_layers
        self.freeze_ssl_n_layers = freeze_ssl_n_layers
        self.output_attentions = output_attentions
        self.output_hidden_states = output_hidden_states
        self.normalize_waveform = normalize_waveform

        # Load WavLM model
        self.model = WavLMModel.from_pretrained(model_name_or_path)

        # Handle layer freezing
        if freeze_ssl_n_layers > 0:
            self._freeze_layers(freeze_ssl_n_layers)

    def _freeze_layers(self, n_layers):
        """Freeze the first n_layers layers of the WavLM encoder.

        Args:
            n_layers: Number of layers to freeze.
        """
        # Freeze feature encoder
        if n_layers > 0:
            for param in self.model.feature_extractor.parameters():
                param.requires_grad = False

            # Freeze encoder layers
            encoder_layers = self.model.encoder.layers
            total_layers = len(encoder_layers)
            layers_to_freeze = min(n_layers - 1, total_layers)  # -1 because feature_extractor counts as one layer

            if layers_to_freeze > 0:
                for i in range(layers_to_freeze):
                    for param in encoder_layers[i].parameters():
                        param.requires_grad = False

    def forward(self, x):
        """Forward pass through the WavLM encoder.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, channels)

        Returns:
            Extracted features of shape (batch_size, sequence_length, ssl_out_dim)
        """
        # Handle shape: convert (batch_size, sequence_length, channels) to (batch_size, sequence_length)
        if x.ndim == 3:
            x = x.squeeze(-1)  # Remove channel dimension if present

        # Normalize input if specified
        if self.normalize_waveform:
            x = x / (torch.max(torch.abs(x), dim=1, keepdim=True)[0] + 1e-8)

        # WavLM forward pass
        outputs = self.model(
            x,
            output_attentions=self.output_attentions,
            output_hidden_states=self.output_hidden_states,
            return_dict=True
        )

        return outputs.last_hidden_state


@ModelRegistry.register_ssl_encoder("wavlm_weighted")
class WavLMWeightedEncoder(nn.Module):
    """WavLM encoder with trainable weights for layer averaging (mean after weighting)."""
    def __init__(self,
                 model_name_or_path: str = "microsoft/wavlm-base-plus",
                 ssl_out_dim: int = 768,
                 freeze_ssl_n_layers: int = 0,
                 normalize_waveform: bool = True):
        super().__init__()
        self.model = WavLMModel.from_pretrained(model_name_or_path)
        self.normalize_waveform = normalize_waveform
        self.freeze_ssl_n_layers = freeze_ssl_n_layers
        if freeze_ssl_n_layers > 0:
            self._freeze_layers(freeze_ssl_n_layers)
        n_layers = self.model.config.num_hidden_layers + 1
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))

    def _freeze_layers(self, n_layers):
        if n_layers > 0:
            for param in self.model.feature_extractor.parameters():
                param.requires_grad = False
            encoder_layers = self.model.encoder.layers
            total_layers = len(encoder_layers)
            layers_to_freeze = min(n_layers - 1, total_layers)
            if layers_to_freeze > 0:
                for i in range(layers_to_freeze):
                    for param in encoder_layers[i].parameters():
                        param.requires_grad = False

    def forward(self, x):
        if x.ndim == 3:
            x = x.squeeze(-1)
        if self.normalize_waveform:
            x = x / (torch.max(torch.abs(x), dim=1, keepdim=True)[0] + 1e-8)
        outputs = self.model(x, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states

        stack = torch.stack(hidden_states, dim=0)
        weights = torch.softmax(self.layer_logits, dim=0)
        weighted_avg = (weights.view(-1, 1, 1, 1) * stack).sum(dim=0)
        return weighted_avg
