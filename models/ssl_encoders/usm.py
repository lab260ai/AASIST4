import torch
import torch.nn as nn

# pylint: disable=no-name-in-module
from transformers import Gemma3nAudioEncoder, Gemma3nAudioFeatureExtractor

from ..registry import ModelRegistry


@ModelRegistry.register_ssl_encoder("usm")
class USMEncoder(nn.Module):
    """SSL encoder based on Google's USM audio encoder."""

    def __init__(
        self,
        encoder_id: str = "Atotti/google-usm",
        source_model_id: str = "google/gemma-3n-e2b-it",
        hf_token: str | None = None,
    ):
        super().__init__()
        self.model = Gemma3nAudioEncoder.from_pretrained(
            encoder_id,
            token=hf_token,
        )
        self.feature_extractor = Gemma3nAudioFeatureExtractor.from_pretrained(
            source_model_id,
            token=hf_token,
        )
        self.temporal_proj = nn.Linear(26, 200)

    def extract_feats(self, audio: torch.Tensor):
        raw_speech = self._to_raw_speech(audio)
        output = self.feature_extractor(
            raw_speech=raw_speech,
            sampling_rate=16000,
            return_tensors="pt",
        )
        output = {
            k: v.to(audio.device, audio.dtype)
            for k, v in output.items()
        }
        return output

    @staticmethod
    def _to_raw_speech(audio: torch.Tensor):
        if isinstance(audio, (list, tuple)):
            return [torch.as_tensor(w).flatten().cpu().numpy() for w in audio]

        if audio.ndim == 3:
            if audio.shape[1] == 1:
                audio = audio.squeeze(1)
            elif audio.shape[-1] == 1:
                audio = audio.squeeze(-1)

        if audio.ndim == 2:
            return [w.detach().cpu().numpy() for w in audio]
        return [audio.detach().cpu().numpy()]

    def forward(self, inputs):
        audio_mel = inputs["input_features"]
        audio_mel_mask = (inputs["input_features_mask"] == 0)
        audio_encodings, _ = self.model(
            audio_mel=audio_mel,
            audio_mel_mask=audio_mel_mask
        )
        return self.temporal_proj(audio_encodings.transpose(-1, -2)).transpose(-1, -2)


@ModelRegistry.register_ssl_encoder("usm_weighted")
class USMWeightedEncoder(nn.Module):
    """USM encoder with trainable layer-wise weighted averaging."""

    def __init__(
        self,
        encoder_id: str = "Atotti/google-usm",
        source_model_id: str = "google/gemma-3n-e2b-it",
        hf_token: str | None = None,
    ):
        super().__init__()
        self.model = Gemma3nAudioEncoder.from_pretrained(encoder_id, token=hf_token)
        self.feature_extractor = Gemma3nAudioFeatureExtractor.from_pretrained(
            source_model_id, token=hf_token
        )
        self.temporal_proj = nn.Linear(26, 200)
        n_layers = getattr(self.model.config, "num_hidden_layers", 24) + 1
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))

    def extract_feats(self, audio: torch.Tensor):
        raw_speech = USMEncoder._to_raw_speech(audio)
        output = self.feature_extractor(
            raw_speech=raw_speech, sampling_rate=16000, return_tensors="pt"
        )
        output = {k: v.to(audio.device, audio.dtype) for k, v in output.items()}
        return output

    def forward(self, inputs):
        audio_mel = inputs["input_features"]
        audio_mel_mask = inputs["input_features_mask"] == 0
        try:
            outputs = self.model(
                audio_mel=audio_mel,
                audio_mel_mask=audio_mel_mask,
                output_hidden_states=True,
                return_dict=True,
            )
        except TypeError:
            audio_encodings, _ = self.model(
                audio_mel=audio_mel, audio_mel_mask=audio_mel_mask
            )
            return self.temporal_proj(
                audio_encodings.transpose(-1, -2)
            ).transpose(-1, -2)
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None:
            audio_encodings = (
                outputs[0]
                if isinstance(outputs, tuple)
                else getattr(outputs, "last_hidden_state", outputs)
            )
            return self.temporal_proj(
                audio_encodings.transpose(-1, -2)
            ).transpose(-1, -2)
        stack = torch.stack(hidden_states, dim=0)
        n_hidden, n_logits = len(hidden_states), len(self.layer_logits)
        if n_logits >= n_hidden:
            logits = self.layer_logits[:n_hidden]
        else:
            extra = self.layer_logits[-1].expand(n_hidden - n_logits)
            logits = torch.cat([self.layer_logits, extra], dim=0)
        weights = torch.softmax(logits, dim=0)
        weighted = (weights.view(-1, 1, 1, 1) * stack).sum(dim=0)
        return self.temporal_proj(weighted.transpose(-1, -2)).transpose(-1, -2)

