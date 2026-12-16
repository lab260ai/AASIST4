"""HuggingFace Wav2Vec2 encoder implementation for AASIST3.1."""

import torch, os
import torch.nn as nn
from transformers import Wav2Vec2Model

from ..registry import ModelRegistry


@ModelRegistry.register_ssl_encoder("w2v2")
class Wav2Vec2Encoder(nn.Module):
    """SSL encoder based on Hugging Face's Wav2Vec2 model."""

    def __init__(self,
                 model_name_or_path: str = "facebook/wav2vec2-base-960h",
                 ssl_out_dim: int = 768,
                 use_ssl_n_layers: int = None,
                 freeze_ssl_n_layers: int = 0,
                 output_attentions: bool = False,
                 output_hidden_states: bool = False,
                 normalize_waveform: bool = True,
                 gradient_checkpointing: bool = False):
        """Initialize the Wav2Vec2 encoder.

        Args:
            model_name_or_path: HuggingFace model name or path to local model.
            ssl_out_dim: Output dimension of the Wav2Vec2 encoder.
            use_ssl_n_layers: Number of Wav2Vec2 layers to use. If None, use all layers.
            freeze_ssl_n_layers: Number of Wav2Vec2 layers to freeze during training.
            output_attentions: Whether to output attentions.
            output_hidden_states: Whether to output hidden states.
            normalize_waveform: Whether to normalize the waveform input.
            gradient_checkpointing: Recompute encoder activations during backward.
        """
        super().__init__()

        self.model_name_or_path = model_name_or_path
        self.ssl_out_dim = ssl_out_dim
        self.use_ssl_n_layers = use_ssl_n_layers
        self.freeze_ssl_n_layers = freeze_ssl_n_layers
        self.output_attentions = output_attentions
        self.output_hidden_states = output_hidden_states
        self.normalize_waveform = normalize_waveform

        # Load Wav2Vec2 model
        self.model = Wav2Vec2Model.from_pretrained(
            model_name_or_path,
            gradient_checkpointing=False)
        self.model.config.apply_spec_augment = False
        self.model.masked_spec_embed = None
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        # Handle layer freezing
        if freeze_ssl_n_layers > 0:
            self._freeze_layers(freeze_ssl_n_layers)

    def _freeze_layers(self, n_layers):
        """Freeze the first n_layers layers of the Wav2Vec2 encoder.

        Args:
            n_layers: Number of layers to freeze.
        """
        # Freeze feature extractor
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
        """Forward pass through the Wav2Vec2 encoder.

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

        # Wav2Vec2 forward pass
        outputs = self.model(
            x,
            output_attentions=self.output_attentions,
            output_hidden_states=self.output_hidden_states,
            return_dict=True
        )

        # Extract last hidden state
        last_hidden_state = outputs.last_hidden_state

        # Optionally use only a subset of layers (if use_ssl_n_layers is set and output_hidden_states is True)
        if self.use_ssl_n_layers is not None and self.output_hidden_states and outputs.hidden_states is not None:
            # Use the last N hidden states and concatenate or average them
            selected = outputs.hidden_states[-self.use_ssl_n_layers:]
            last_hidden_state = torch.mean(torch.stack(selected, dim=0), dim=0)
        del outputs

        return last_hidden_state


@ModelRegistry.register_ssl_encoder("w2v2_weighted")
class Wav2Vec2WeightedEncoder(nn.Module):
    """Wav2Vec2 encoder with trainable weights for layer averaging (mean after weighting)."""
    def __init__(self,
                 model_name_or_path: str = "facebook/wav2vec2-base-960h",
                 ssl_out_dim: int = 768,
                 freeze_ssl_n_layers: int = 0,
                 normalize_waveform: bool = True):
        super().__init__()
        self.model = Wav2Vec2Model.from_pretrained(model_name_or_path)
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
        hidden_states = outputs.hidden_states  # tuple: (layer0, ..., layerN)
        stack = torch.stack(hidden_states, dim=0)  # (layers, batch, seq, dim)
        weights = torch.softmax(self.layer_logits, dim=0)
        weighted_avg = (weights.view(-1, 1, 1, 1) * stack).sum(dim=0)
        return weighted_avg


@ModelRegistry.register_ssl_encoder("w2v2_gating")
class Wav2Vec2GatedEncoder(nn.Module):
    """Wav2Vec2 encoder with utterance-wise router for adaptive layer weighting."""
    def __init__(
        self,
        model_name_or_path: str = "facebook/wav2vec2-base-960h",
        ssl_out_dim: int = 768,
        freeze_ssl_n_layers: int = 0,
        normalize_waveform: bool = True,
        router_hidden_dim: int = 256,
    ):
        super().__init__()
        self.model = Wav2Vec2Model.from_pretrained(model_name_or_path, use_flash_attention_2=os.getenv("ENABLE_FLASH_ATTENTION2", "false").lower() == "true")
        self.normalize_waveform = normalize_waveform

        if freeze_ssl_n_layers > 0:
            self._freeze_layers(freeze_ssl_n_layers)

        self.n_layers = self.model.config.num_hidden_layers + 1

        # (mu,std) over time -> per-layer embedding
        self.router_layer1 = nn.Linear(2 * ssl_out_dim, router_hidden_dim)
        # utterance embedding -> logits over layers
        self.router_layer2 = nn.Linear(router_hidden_dim, self.n_layers)

    def _freeze_layers(self, n_layers):
        for p in self.model.feature_extractor.parameters():
            p.requires_grad = False
        encoder_layers = self.model.encoder.layers
        layers_to_freeze = min(n_layers - 1, len(encoder_layers))
        for i in range(layers_to_freeze):
            for p in encoder_layers[i].parameters():
                p.requires_grad = False

    def forward(self, x):
        if x.ndim == 3:
            x = x.squeeze(-1)
        if self.normalize_waveform:
            x = x / (torch.max(torch.abs(x), dim=1, keepdim=True)[0] + 1e-8)

        outputs = self.model(x, output_hidden_states=True, return_dict=True)
        stack = torch.stack(outputs.hidden_states, dim=0)  # (L,B,T,D)
        L, B, T, D = stack.shape

        # pooled stats over time (utterance-wise per layer)
        mu = stack.mean(dim=2)  # (L,B,D)
        var = (stack - mu.unsqueeze(2)).pow(2).mean(dim=2)
        std = (var + 1e-5).sqrt()  # (L,B,D)

        stats = torch.cat([mu, std], dim=-1)  # (L,B,2D)

        h = torch.relu(self.router_layer1(stats))  # (L,B,H)
        u = h.mean(dim=0)  # (B,H)  pool over layers -> utterance embedding

        layer_logits = self.router_layer2(u)  # (B,L)
        weights = torch.softmax(layer_logits, dim=-1)            # (B,L)

        # reweight stack with utterance-wise weights
        stack_b = stack.permute(1, 0, 2, 3)                      # (B,L,T,D)
        fused = (weights.view(B, L, 1, 1) * stack_b).sum(dim=1)  # (B,T,D)
        return fused
