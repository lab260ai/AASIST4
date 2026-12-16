import torch
import torch.nn as nn
from transformers import Wav2Vec2BertModel, AutoFeatureExtractor
from ..registry import ModelRegistry


@ModelRegistry.register_ssl_encoder("w2v_bert_2")
class W2VBERT2Encoder(nn.Module):
    """SSL encoder based on Hugging Face's Wav2Vec2 BERT 2.0 model."""

    def __init__(self, model_name_or_path: str = "facebook/w2v-bert-2.0"):
        super().__init__()
        self.model = Wav2Vec2BertModel.from_pretrained(model_name_or_path)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name_or_path)

    def extract_feats(self, audio):
        audio = audio[..., :64200]

        if audio.ndim == 3:
            audio = audio.squeeze(1)
        if audio.ndim == 2:
            raw_speech = [waveform.cpu() for waveform in audio]
        else:
            raw_speech = audio.cpu()

        output = self.feature_extractor(
            raw_speech=raw_speech,
            sampling_rate=16000,
            return_tensors="pt",
        )
        output = {k: v.to(audio.dtype).to(audio.device) for k, v in output.items()}
        return output

    def forward(self, inputs):
        """Forward pass through the Xcodec2 encoder.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, channels)

        Returns:
            Extracted features of shape (batch_size, sequence_length, ssl_out_dim)
        """
        outp = self.model(**inputs).last_hidden_state
        return outp


@ModelRegistry.register_ssl_encoder("w2v_bert_2_weighted")
class W2VBERT2WeightedEncoder(nn.Module):
    """W2V-BERT 2.0 encoder with trainable layer-wise weighted averaging."""

    def __init__(self, model_name_or_path: str = "facebook/w2v-bert-2.0"):
        super().__init__()
        self.model = Wav2Vec2BertModel.from_pretrained(model_name_or_path)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name_or_path)
        n_layers = self.model.config.num_hidden_layers + 1
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))

    def extract_feats(self, audio):
        audio = audio[..., :64200]

        if audio.ndim == 3:
            audio = audio.squeeze(1)
        if audio.ndim == 2:
            raw_speech = [waveform.cpu() for waveform in audio]
        else:
            raw_speech = audio.cpu()

        output = self.feature_extractor(
            raw_speech=raw_speech,
            sampling_rate=16000,
            return_tensors="pt",
        )
        output = {k: v.to(audio.dtype).to(audio.device) for k, v in output.items()}
        return output

    def forward(self, inputs):
        outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states
        stack = torch.stack(hidden_states, dim=0)  # (layers, batch, seq, dim)
        n_hidden, n_logits = len(hidden_states), len(self.layer_logits)
        if n_logits >= n_hidden:
            logits = self.layer_logits[:n_hidden]
        else:
            pad = nn.functional.pad(
                self.layer_logits.unsqueeze(0),
                (0, n_hidden - n_logits),
                value=self.layer_logits[-1].item(),
            ).squeeze(0)
            logits = pad
        weights = torch.softmax(logits, dim=0)
        weighted_avg = (weights.view(-1, 1, 1, 1) * stack).sum(dim=0)
        return weighted_avg
