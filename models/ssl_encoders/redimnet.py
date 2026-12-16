"""HuggingFace Xcodec2 encoder implementation for AASIST3.1."""
import torch
import torch.nn as nn

from ..registry import ModelRegistry


@ModelRegistry.register_ssl_encoder("redimnet")
class RedimnetEncoder(nn.Module):
    """SSL encoder based on Hugging Face's Redimnet model."""

    def __init__(self,  model_name: str = "b6", train_type: str = "ft_lm", dataset: str = "vox2"):
        super().__init__()

        model = torch.hub.load('IDRnD/ReDimNet',
                               'ReDimNet',
                               model_name=model_name,
                               train_type=train_type,
                               dataset=dataset)
        self.spec = model.spec.torchfbank[2]
        self.spec_norm = model.spec.spec_norm
        self.model = model.backbone
        self.proj = nn.Linear(270, 200)

    def forward(self, inputs):
        """Forward pass through the Redimnet encoder.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, channels)

        Returns:
            Extracted features of shape (batch_size, sequence_length, ssl_out_dim)
        """
        dtype = inputs.dtype
        with torch.no_grad():
            spec = self.spec_norm((self.spec(inputs.float()) + +1e-6).log()).to(dtype)
        #spec = self.spec(inputs).to(self.model.dtype)
        if spec.ndim == 3:
            spec = spec.unsqueeze(1)
        return self.proj(self.model(spec)).transpose(-1, -2)
