from torch import nn
import torch
import torch.nn.functional as F

from transformers import  AutoFeatureExtractor
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
from transformers.feature_extraction_sequence_utils import SequenceFeatureExtractor
from transformers.utils import logging
from transformers.audio_utils import mel_filter_bank

from ..registry import ModelRegistry

logger = logging.get_logger(__name__)


class WhisperFeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_features"]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.n_fft = kwargs.get("n_fft", 400)
        self.hop_length = kwargs.get("hop_length", 160)
        self.feature_size = kwargs.get("feature_size", 80)
        self.sampling_rate = kwargs.get("sampling_rate", 16000)
        self.dither = kwargs.get("dither", 0.0)

        # Create mel filters and window as plain tensors (NOT registered buffers)
        mel_filters = mel_filter_bank(
            num_frequency_bins=1 + self.n_fft // 2,
            num_mel_filters=self.feature_size,
            min_frequency=0.0,
            max_frequency=8000.0,
            sampling_rate=16000,
            norm="slaney",
            mel_scale="slaney",
        )
        self.mel_filters = torch.from_numpy(mel_filters).float()  # plain attribute
        self.window = torch.hann_window(self.n_fft).float()       # plain attribute

    def _torch_extract_fbank_features(self, waveform: torch.Tensor) -> torch.Tensor:
        device = waveform.device
        dtype = waveform.dtype

        if waveform.ndim == 3:
            waveform = waveform.squeeze(1)  # (B, 1, T) → (B, T)

        mel_filters = self.mel_filters.to(device, dtype)
        window = self.window.to(device, dtype)

        if self.dither > 0:
            waveform = waveform + self.dither * torch.randn_like(waveform)

        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=window,
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        magnitudes = stft.abs().pow(2)
        # Fix: mel_filters shape is (num_mel, n_freqs), so matmul order matters
        mel_spec = torch.matmul(magnitudes.transpose(-1, -2), mel_filters.to(magnitudes.dtype)).transpose(-1, -2)

        log_spec = torch.clamp(mel_spec, min=1e-10).log10()

        if log_spec.dim() == 3:
            max_val = log_spec.amax(dim=(1, 2), keepdim=True)
        else:
            max_val = log_spec.max()
        log_spec = torch.maximum(log_spec, max_val - 8.0)
        log_spec = (log_spec + 4.0) / 4.0

        # === PAD TO 3000 FRAMES (time dimension = last dim) ===
        current_frames = log_spec.shape[-1]
        if current_frames < 3000:
            pad_right = 3000 - current_frames
            log_spec = F.pad(log_spec, (0, pad_right), mode='constant', value=0.0)
        elif current_frames > 3000:
            log_spec = log_spec[..., :3000]  # truncate if too long

        return log_spec

    def __call__(self, raw_speech: torch.Tensor, **kwargs):
        input_features = self._torch_extract_fbank_features(raw_speech)
        return input_features

@ModelRegistry.register_ssl_encoder("qwen_omni_aut")
class QwenOmniEncoder(nn.Module):
    def __init__(self, model_name_or_path: str = "Atotti/Qwen3-Omni-AudioTransformer"):
        super().__init__()
        self.model = Qwen3OmniMoeAudioEncoder.from_pretrained(model_name_or_path)

        import sys
        sys.modules["transformers.models.whisper.feature_extraction_whisper"] = type('module', (), {
            "WhisperFeatureExtractor": WhisperFeatureExtractor
        })
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name_or_path)
        self.temporal_proj = nn.Linear(52, 200)


    def extract_feats(self, audio):
        return self.feature_extractor(audio).to(self.model.dtype)[..., :400]

    def forward(self, mel):
        if mel.ndim == 2:
            mel = mel.unsqueeze(0)
        if mel.ndim != 3:
            raise ValueError(f"Unexpected mel shape: {mel.shape}")

        batch_size, n_mel, seq_len = mel.shape
        feature_lens = torch.full(
            (batch_size,),
            seq_len,
            device=mel.device,
            dtype=torch.long,
        )

        input_features = mel.permute(1, 0, 2).contiguous().view(n_mel, batch_size * seq_len)
        hidden_states = self.model(input_features, feature_lens=feature_lens).last_hidden_state
        hidden_states = hidden_states.view(batch_size, -1, hidden_states.shape[-1])
        return self.temporal_proj(hidden_states.transpose(-1, -2)).transpose(-1, -2)


@ModelRegistry.register_ssl_encoder("qwen_omni_aut_weighted")
class QwenOmniWeightedEncoder(nn.Module):
    """Qwen3-Omni audio encoder with trainable layer-wise weighted averaging."""

    def __init__(self, model_name_or_path: str = "Atotti/Qwen3-Omni-AudioTransformer"):
        super().__init__()
        self.model = Qwen3OmniMoeAudioEncoder.from_pretrained(model_name_or_path)

        import sys
        sys.modules["transformers.models.whisper.feature_extraction_whisper"] = type('module', (), {
            "WhisperFeatureExtractor": WhisperFeatureExtractor
        })
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name_or_path)
        self.temporal_proj = nn.Linear(52, 200)

        n_layers = getattr(self.model.config, "encoder_layers", 32) + 1
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))

    def extract_feats(self, audio):
        return self.feature_extractor(audio).to(self.model.dtype)[..., :400]

    def _make_input(self, mel):
        if mel.ndim == 2:
            mel = mel.unsqueeze(0)
        if mel.ndim != 3:
            raise ValueError(f"Unexpected mel shape: {mel.shape}")
        batch_size, n_mel, seq_len = mel.shape
        feature_lens = torch.full(
            (batch_size,), seq_len, device=mel.device, dtype=torch.long
        )
        input_features = mel.permute(1, 0, 2).contiguous().view(n_mel, batch_size * seq_len)
        return input_features, feature_lens, batch_size

    def forward(self, mel):
        input_features, feature_lens, batch_size = self._make_input(mel)
        try:
            outputs = self.model(
                input_features, feature_lens=feature_lens, output_hidden_states=True
            )
        except TypeError:
            outputs = self.model(input_features, feature_lens=feature_lens)
            last = outputs.last_hidden_state.view(batch_size, -1, outputs.last_hidden_state.shape[-1])
            return self.temporal_proj(last.transpose(-1, -2)).transpose(-1, -2)

        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None:
            last = outputs.last_hidden_state.view(batch_size, -1, outputs.last_hidden_state.shape[-1])
            return self.temporal_proj(last.transpose(-1, -2)).transpose(-1, -2)

        stack = torch.stack(hidden_states, dim=0)  # (layers, tokens, dim)
        n_hidden, n_logits = len(hidden_states), len(self.layer_logits)
        if n_logits >= n_hidden:
            logits = self.layer_logits[:n_hidden]
        else:
            extra = self.layer_logits[-1].expand(n_hidden - n_logits)
            logits = torch.cat([self.layer_logits, extra], dim=0)
        weights = torch.softmax(logits, dim=0)
        weighted = (weights.view(-1, 1, 1) * stack).sum(dim=0)  # (tokens, dim)
        weighted = weighted.view(batch_size, -1, weighted.shape[-1])
        return self.temporal_proj(weighted.transpose(-1, -2)).transpose(-1, -2)
