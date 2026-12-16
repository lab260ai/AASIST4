from transformers import Wav2Vec2Model
import torch
from torch import nn
from typing import List
from ..registry import ModelRegistry


def get_encoder_layer_features(model, input_values: torch.Tensor) -> List[torch.Tensor]:
    """Извлекает фичи каждого трансформерного слоя через встроенный механизм HF."""
    # output_hidden_states=True возвращает кортеж:
    # [0] - выход feature_extractor (свёртки), [1:] - выходы трансформерных слоёв
    outputs = model(input_values, output_hidden_states=True)
    return [h for h in outputs.hidden_states[1:]]


@ModelRegistry.register_ssl_encoder("w2v2_omniasr")
class Wav2Vec2OmniASREncoder(nn.Module):
    """SSL encoder based on Hugging Face's Wav2Vec2 model."""

    def __init__(self,
                 model_name_or_path: str = "your/custom/wav2vec2-weights",
                 ssl_out_dim: int = 768,
                 output_hidden_states: bool = False,
                 normalize_waveform: bool = True):
        super().__init__()
        self.model_name_or_path = model_name_or_path
        self.ssl_out_dim = ssl_out_dim
        self.output_hidden_states = output_hidden_states
        self.normalize_waveform = normalize_waveform

        # Загружаем классический wav2vec2 из HF
        self.model = Wav2Vec2Model.from_pretrained(model_name_or_path)

        # В HF Wav2Vec2Model нет quantizer/final_proj, как в fairseq2.
        # Модель сразу возвращает hidden_states, поэтому замена на Identity не требуется.

    def forward(self, x):
        if x.ndim == 3:
            x = x.squeeze(-1)  # Убираем размерность канала, если есть

        if self.normalize_waveform:
            x = x / (torch.max(torch.abs(x), dim=1, keepdim=True)[0] + 1e-8)

        outputs = self.model(x)
        return outputs.last_hidden_state


@ModelRegistry.register_ssl_encoder("w2v2_omniasr_weighted")
class Wav2Vec2OmniASRWeightedEncoder(nn.Module):
    """Wav2Vec2 encoder with trainable weights for layer averaging (mean after weighting)."""
    def __init__(self,
                 model_name_or_path: str = "your/custom/wav2vec2-weights",
                 ssl_out_dim: int = 768,
                 normalize_waveform: bool = True):
        super().__init__()
        self.model = Wav2Vec2Model.from_pretrained(model_name_or_path)
        self.normalize_waveform = normalize_waveform
        self.n_layers = self.model.config.num_hidden_layers
        self.layer_logits = nn.Parameter(torch.zeros(self.n_layers))

    def forward(self, x):
        if x.ndim == 3:
            x = x.squeeze(-1)
        if self.normalize_waveform:
            x = x / (torch.max(torch.abs(x), dim=1, keepdim=True)[0] + 1e-8)

        layer_outputs = get_encoder_layer_features(self.model, x)
        stack = torch.stack(layer_outputs, dim=0)  # (layers, batch, seq, dim)
        weights = torch.softmax(self.layer_logits, dim=0)
        weighted_avg = (weights.view(-1, 1, 1, 1) * stack).sum(dim=0)
        return weighted_avg


@ModelRegistry.register_ssl_encoder("w2v2_omniasr_gating")
class Wav2Vec2OmniASRGatedEncoder(nn.Module):
    """Wav2Vec2 encoder with utterance-wise router for adaptive layer weighting."""
    def __init__(
        self,
        model_name_or_path: str = "your/custom/wav2vec2-weights",
        ssl_out_dim: int = 768,
        normalize_waveform: bool = True,
        router_hidden_dim: int = 256,
    ):
        super().__init__()
        self.model = Wav2Vec2Model.from_pretrained(model_name_or_path)
        self.normalize_waveform = normalize_waveform
        self.n_layers = self.model.config.num_hidden_layers
        self.router_layer1 = nn.Linear(2 * ssl_out_dim, router_hidden_dim)
        self.router_layer2 = nn.Linear(router_hidden_dim, self.n_layers)

    def forward(self, x):
        if x.ndim == 3:
            x = x.squeeze(-1)
        if self.normalize_waveform:
            x = x / (torch.max(torch.abs(x), dim=1, keepdim=True)[0] + 1e-8)

        layer_outputs = get_encoder_layer_features(self.model, x)
        stack = torch.stack(layer_outputs, dim=0)
        L, B, T, D = stack.shape

        mu = stack.mean(dim=2)  # (L,B,D)
        var = (stack - mu.unsqueeze(2)).pow(2).mean(dim=2)
        std = (var + 1e-5).sqrt()  # (L,B,D)

        stats = torch.cat([mu, std], dim=-1)  # (L,B,2D)
        h = torch.relu(self.router_layer1(stats))  # (L,B,H)
        u = h.mean(dim=0)

        layer_logits = self.router_layer2(u)  # (B,L)
        weights = torch.softmax(layer_logits, dim=-1)            # (B,L)

        stack_b = stack.permute(1, 0, 2, 3)                      # (B,L,T,D)
        fused = (weights.view(B, L, 1, 1) * stack_b).sum(dim=1)  # (B,T,D)
        return fused


if __name__ == "__main__":
    model_1 = Wav2Vec2OmniASREncoder("ylacombe/omniASR_W2V_300M_SSL")
    model_2 = Wav2Vec2OmniASRWeightedEncoder("ylacombe/omniASR_W2V_300M_SSL")
    model_3 = Wav2Vec2OmniASRGatedEncoder("ylacombe/omniASR_W2V_300M_SSL")

    inpt = torch.randn((1, 64000))

    model_1(inpt)
    model_2(inpt)
    model_3(inpt)
