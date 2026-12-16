"""HuggingFace Xcodec2 encoder implementation for AASIST3.1."""
import json
from typing import Union, Optional, Dict, Any

import torch
import torch.nn as nn

from transformers.feature_extraction_sequence_utils import SequenceFeatureExtractor
from transformers.utils import TensorType
from transformers import Xcodec2Model, BatchFeature, AutoFeatureExtractor
from transformers.audio_utils import (
    mel_filter_bank,
    window_function,
)

from ..registry import ModelRegistry


class Xcodec2FeatureExtractor(SequenceFeatureExtractor):
    model_type = "xcodec2"  # Add model type for proper identification
    model_input_names = ["audio_spectrogram", "audio", "padding_mask"]

    def __init__(
        self,
        feature_size=80,
        sampling_rate=16000,
        n_fft=512,
        window_length=400,
        num_mel_bins=80,
        padding_value=1.0,
        stride=2,
        n_channels=1,
        spec_hop_length=160,
        hop_length=320,
        pre_padding_value=0.0,
        **kwargs,
    ):
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value, **kwargs)

        # Store initialization parameters for serialization
        self.feature_size = feature_size
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft
        self.window_length = window_length
        self.num_mel_bins = num_mel_bins
        self.padding_value = padding_value
        self.stride = stride
        self.n_channels = n_channels
        self.spec_hop_length = spec_hop_length
        self.hop_length = hop_length
        self.pre_padding_value = pre_padding_value

        # For DAC-like padding before Mel feature extraction
        self.n_channels = n_channels
        self.hop_length = hop_length
        self.pre_padding_value = pre_padding_value

        # filter bank like SeamlessM4T
        self.n_fft = n_fft
        self.num_mel_bins = num_mel_bins
        self.stride = stride
        self.window_length = window_length
        self.mel_floor = 1.192092955078125e-07
        self.preemphasis = 0.97
        self.spec_hop_length = spec_hop_length
        self.spec_power = 2.0
        self.spec_center = False
        self.spec_remove_dc_offset = True

    @property
    def mel_filters(self):
        """Lazy load mel filters to avoid serialization issues."""
        if not hasattr(self, '_mel_filters'):
            self._mel_filters = mel_filter_bank(
                num_frequency_bins=self.n_fft // 2 + 1,
                num_mel_filters=self.num_mel_bins,
                min_frequency=20,
                max_frequency=self.sampling_rate // 2,
                sampling_rate=self.sampling_rate,
                norm=None,
                mel_scale="kaldi",
                triangularize_in_mel_space=True,
            )
        return self._mel_filters

    @property
    def window(self):
        """Lazy load window function to avoid serialization issues."""
        if not hasattr(self, '_window'):
            self._window = window_function(self.window_length, "povey", periodic=False)
        return self._window

    @property
    def initial_padder(self):
        """Lazy load initial padder to avoid serialization issues."""
        if not hasattr(self, '_initial_padder'):
            from transformers import SequenceFeatureExtractor
            self._initial_padder = SequenceFeatureExtractor(
                feature_size=self.n_channels,
                sampling_rate=self.sampling_rate,
                padding_value=self.pre_padding_value,
            )
            self._initial_padder.model_input_names = ["audio", "padding_mask"]
        return self._initial_padder

    def _extract_fbank_features_torch_tensor(
        self,
        audio_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """
        torch-based mel-filter bank feature extraction for tensor input - FULL BATCH VERSION.
        """
        device = audio_tensor.device

        # Move parameters to the same device as input
        window = torch.from_numpy(self.window).to(device)
        mel_filters = torch.from_numpy(self.mel_filters).to(device)

        # Ensure proper shape: (batch_size, channels, seq_len) -> (batch_size, seq_len) for mono
        if audio_tensor.dim() == 3 and audio_tensor.shape[1] == 1:
            audio_tensor = audio_tensor.squeeze(1)  # Remove channel dim for mono: (batch, seq_len)
        elif audio_tensor.dim() == 3 and audio_tensor.shape[1] > 1:
            raise ValueError(f"Multi-channel audio not supported, got {audio_tensor.shape[1]} channels")

        # Apply Kaldi scaling to entire batch: (batch_size, seq_len) -> (batch_size, seq_len)
        processed_audio = audio_tensor * (2**15)

        stft_result = torch.stft(
            processed_audio,
            n_fft=self.n_fft,
            hop_length=self.spec_hop_length,
            win_length=self.window_length,
            window=window,
            center=self.spec_center,
            pad_mode='constant',
            normalized=False,
            onesided=True,
            return_complex=True
        )  # Shape: (batch_size, freq_bins, time_frames)

        # Compute magnitude squared for the entire batch
        spec_power = stft_result.abs().pow(self.spec_power)  # (batch_size, freq_bins, time_frames)

        mel_spec = torch.matmul(spec_power.transpose(-1, -2), mel_filters.to(spec_power.dtype)).transpose(-1, -2)

        # Apply log transformation
        log_mel_spec = torch.log(torch.clamp(mel_spec, min=self.mel_floor))  # (batch_size, num_mel_bins, time_frames)

        # Transpose to (batch_size, time_frames, num_mel_bins) to match expected format
        features_batch = log_mel_spec.transpose(-1, -2)

        return features_batch


    def __call__(
        self,
        audio: Union[torch.Tensor],  # Now accepts tensor directly
        padding: Union[bool, str] = True,
        max_length: Optional[int] = None,
        truncation: bool = False,
        return_tensors: Optional[Union[str, TensorType]] = None,
        sampling_rate: Optional[int] = None,
        do_normalize_per_mel_bins: Optional[bool] = True,
        use_torch: bool = True,  # Default changed to True for tensor support
        **kwargs,
    ) -> BatchFeature:

        if sampling_rate is not None:
            if sampling_rate != self.sampling_rate:
                raise ValueError(
                    f"The model corresponding to this feature extractor: {self} was trained using a sampling rate of"
                    f" {self.sampling_rate}. Please make sure that the provided `audio` input was sampled with"
                    f" {self.sampling_rate} and not {sampling_rate}."
                )

        # Direct tensor input - assume it's already on the right device
        audio_tensor = audio

        # Start of restored padding logic
        input_values = {"audio": audio_tensor}

        # Create padding mask initially assuming no padding needed
        batch_size, seq_len = audio_tensor.shape
        padding_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=audio_tensor.device)

        padded_inputs = self.initial_padder.pad(
            BatchFeature(input_values),
            max_length=max_length,
            truncation=truncation,
            padding=padding,
            return_attention_mask=padding,
            pad_to_multiple_of=self.hop_length,
            return_tensors="pt",  # Return as tensors
        )

        if "attention_mask" in padded_inputs:
            padding_mask = padded_inputs.pop("attention_mask").bool()
        else:
            # If no attention mask was returned, create based on original length
            original_lengths = torch.tensor([seq_len] * batch_size, device=audio_tensor.device)
            indices = torch.arange(padded_inputs["audio"].shape[-1], device=audio_tensor.device).unsqueeze(0)
            padding_mask = indices < original_lengths.unsqueeze(1)

        padded_audio = padded_inputs["audio"]

        # Xcodec2 processing between DAC and SeamlessM4T feature extractors
        # See: https://github.com/huggingface/transformers/pull/37868#discussion_r2382396644
        # 1) redundant padding inside modeling of PyPI version (xcodec2==0.1.3)
        # probably accidental on their part, but it is needed to get same results
        # since their logic pads even if input is multiple of hop length
        audio_seq_len = padded_audio.shape[-1]
        hop_padding = self.hop_length - (audio_seq_len % self.hop_length)
        padded_audio = torch.nn.functional.pad(
            padded_audio,
            (0, hop_padding),  # only pad time dim
            mode="constant",
            value=0.0,
        )
        padding_mask = torch.nn.functional.pad(
            padding_mask,
            (0, hop_padding),
            mode="constant",
            value=False,
        )

        # 2) padding before semantic model feature extractor (i.e. that of SeamlessM4TFeatureExtractor)
        semantic_padding = self.hop_length // 2
        semantic_input = torch.nn.functional.pad(
            padded_audio,
            (semantic_padding, semantic_padding),  # only pad time dim
            mode="constant",
            value=0.0,
        )

        mel_features_tensor = self._extract_fbank_features_torch_tensor(semantic_input)

        # Apply normalization per mel bin if requested
        if do_normalize_per_mel_bins:
            # Normalize along the last dimension (mel bins) per batch item
            mean_vals = mel_features_tensor.mean(dim=-1, keepdim=True)  # (batch_size, time_frames, 1)
            var_vals = mel_features_tensor.var(dim=-1, keepdim=True, unbiased=True)  # (batch_size, time_frames, 1)
            mel_features_tensor = (mel_features_tensor - mean_vals) / torch.sqrt(var_vals + 1e-7)

        # Pad mel features with stride reshaping
        audio_spectrogram = mel_features_tensor

        batch_size, num_frames, num_mel_channels = audio_spectrogram.shape

        # Handle mel feature padding to multiple of stride
        if padding and num_frames % self.stride != 0:
            pad_frames = self.stride - (num_frames % self.stride)
            audio_spectrogram = torch.nn.functional.pad(
                audio_spectrogram,
                (0, 0, 0, pad_frames),
                mode='constant',
                value=self.padding_value
            )
            num_frames += pad_frames

        # Trim frames to be divisible by stride and reshape to group adjacent frames (features * stride)
        trimmed_frames = num_frames - (num_frames % self.stride)
        audio_spectrogram = audio_spectrogram[:, :trimmed_frames, :].reshape(
            batch_size, trimmed_frames // self.stride, num_mel_channels * self.stride
        )

        output = {
            "audio_spectrogram": audio_spectrogram.to(audio_tensor.dtype),
            "audio": padded_audio.to(audio_tensor.dtype).unsqueeze(1),
            "padding_mask": padding_mask.to(audio_tensor.dtype).unsqueeze(1)
        }

        return output

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes this instance to a Python dictionary. Returns:
            `dict[str, Any]`: Dictionary of all the attributes that make up this configuration instance.
        """
        # Get all initialization parameters
        output = {
            "feature_size": self.feature_size,
            "sampling_rate": self.sampling_rate,
            "n_fft": self.n_fft,
            "window_length": self.window_length,
            "num_mel_bins": self.num_mel_bins,
            "padding_value": self.padding_value,
            "stride": self.stride,
            "n_channels": self.n_channels,
            "spec_hop_length": self.spec_hop_length,
            "hop_length": self.hop_length,
            "pre_padding_value": self.pre_padding_value,
            "feature_extractor_type": self.__class__.__name__,
        }
        return output

    def to_json_string(self) -> str:
        """
        Serializes this instance to a JSON string.
        """
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, feature_extractor_dict: Dict[str, Any], **kwargs) -> "Xcodec2FeatureExtractor":
        """
        Instantiates a feature extractor of type Xcodec2FeatureExtractor from a Python dictionary of parameters.
        """
        feature_extractor_dict = feature_extractor_dict.copy()
        feature_extractor_dict.update(kwargs)
        return cls(**feature_extractor_dict)


class Xcodec2(Xcodec2Model):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decoder_semantic = nn.Identity()
        self.acoustic_decoder = nn.Identity()
        self.fc1 = nn.Identity()
        self.fc2 = nn.Identity()
        self.quantizer = nn.Identity()


    def encode(self,
        audio,
        audio_spectrogram,
        padding_mask=None,
        return_dict=None,
    ):

        semantic_output = self.semantic_model(audio_spectrogram, output_hidden_states=True)
        semantic_hidden_16 = semantic_output.hidden_states[16]
        semantic_hidden_16 = semantic_hidden_16.transpose(1, 2)
        semantic_encoded = self.semantic_encoder(semantic_hidden_16)

        # 2) Get acoustic embedding
        vq_emb = self.acoustic_encoder(audio)
        vq_emb = vq_emb.transpose(1, 2)

        # 3) Concat embeddings and apply final layers
        if vq_emb.shape[-1] != semantic_encoded.shape[-1]:
            min_len = min(vq_emb.shape[-1], semantic_encoded.shape[-1])
            vq_emb = vq_emb[:, :, :min_len]
            semantic_encoded = semantic_encoded[:, :, :min_len]
        concat_emb = torch.cat([semantic_encoded, vq_emb], dim=1)
        concat_emb = self.fc_prior(concat_emb.transpose(1, 2)).transpose(1, 2)

        return concat_emb


@ModelRegistry.register_ssl_encoder("xcodec2")
class Xcodec2Encoder(nn.Module):
    """SSL encoder based on Hugging Face's XCodec2 model."""

    def __init__(self, model_name_or_path: str = "hf-audio/xcodec2"):
        """Initialize the XCodec2 encoder.

        Args:
            model_name_or_path: HuggingFace model name or path to local model.
        """
        super().__init__()

        self.model_name_or_path = model_name_or_path

        self.model = Xcodec2.from_pretrained(
            model_name_or_path
        )
        import sys
        sys.modules["transformers.models.xcodec2.feature_extraction_xcodec2"] = type('module', (), {
            "Xcodec2FeatureExtractor": Xcodec2FeatureExtractor
         })
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name_or_path)

    def extract_feats(self, audio):
        audio = audio[..., :63680]
        output = self.feature_extractor(
            audio=audio,
            sampling_rate=self.feature_extractor.sampling_rate,
            return_tensors="pt"
        )
        output = {k: v.to(audio.dtype) for k, v in output.items()}
        return output

    def forward(self, inputs):
        """Forward pass through the Xcodec2 encoder.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, channels)

        Returns:
            Extracted features of shape (batch_size, sequence_length, ssl_out_dim)
        """
        return self.model.encode(**inputs).transpose(-1, -2)
