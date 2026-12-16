"""Native published AntiDeepfake architecture; no remote code execution.

XLS-R features -> temporal average pooling -> Linear(D, 2).
The native fairseq implementation is pinned to the revision recommended in
https://github.com/nii-yamagishilab/AntiDeepfake (862efab86f649c04ea31545ce28d13c59560113d).
Labels are [fake, real], matching this project's [spoof, bonafide] output order.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
FAIRSEQ_ROOT = ROOT / 'local/vendor/fairseq-antideepfake'


def fairseq_types():
    if not (FAIRSEQ_ROOT / 'fairseq/models/wav2vec/wav2vec2.py').is_file():
        raise FileNotFoundError('Pinned AntiDeepfake fairseq source is not ready')
    # Compatibility aliases only for this inference process; no package install
    # or source edits are made to the shared conda environment.
    for name, value in (('float', float), ('int', int), ('bool', bool), ('complex', complex)):
        if name not in np.__dict__:
            setattr(np, name, value)
    sys.path.insert(0, str(FAIRSEQ_ROOT))
    import fairseq
    if not Path(fairseq.__file__).resolve().is_relative_to(FAIRSEQ_ROOT):
        raise RuntimeError('An incompatible fairseq version was imported before the pinned source')
    from fairseq.models.wav2vec import Wav2Vec2Model, Wav2Vec2Config
    return Wav2Vec2Model, Wav2Vec2Config


class AntiDeepfakeFrontend(nn.Module):
    def __init__(self, config):
        super().__init__()
        model_type, config_type = fairseq_types()
        cfg = config_type(quantize_targets=True, extractor_mode='layer_norm', layer_norm_first=True,
            final_dim=int(config['codevector_dim']), latent_temp=(2.0, 0.1, 0.999995),
            encoder_layerdrop=0., dropout_input=0., dropout_features=0., dropout=0., attention_dropout=0.,
            conv_bias=bool(config['conv_bias']), encoder_layers=int(config['num_hidden_layers']),
            encoder_embed_dim=int(config['hidden_size']), encoder_ffn_embed_dim=int(config['intermediate_size']),
            encoder_attention_heads=int(config['num_attention_heads']), feature_grad_mult=1.)
        self.model = model_type(cfg)

    def extract_feats(self, audio):
        """Author-recommended waveform LayerNorm, before FSDP casts activations.

        The original evaluator still performs load_audio, mono/resampling,
        preemphasis and crop/pad; this is only model-specific input normalization.
        """
        if audio.ndim == 3:
            audio = audio.squeeze(-1)
        return F.layer_norm(audio.float(), (audio.shape[-1],))


class AntiDeepfakeDetector(nn.Module):
    def __init__(self, config_path):
        super().__init__()
        config = json.loads(Path(config_path).read_text())
        self.m_ssl = AntiDeepfakeFrontend(config)
        self.adap_pool1d = nn.AdaptiveAvgPool1d(1)
        self.proj_fc = nn.Linear(int(config['hidden_size']), 2)

    @property
    def ssl_encoder(self):
        return self.m_ssl

    def forward(self, normalized_waveforms):
        features = self.m_ssl.model(normalized_waveforms, mask=False, features_only=True)['x']
        pooled = self.adap_pool1d(features.transpose(1, 2)).squeeze(-1)
        return self.proj_fc(pooled)

    def count_parameters(self, trainable_only=False):
        count = lambda module: sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
        return {'ssl_encoder': count(self.m_ssl), 'bridge': 0, 'aasist': count(self.proj_fc), 'total': count(self)}
