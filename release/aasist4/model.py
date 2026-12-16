"""AASIST4: speech anti-spoofing (bona fide vs spoof) detector.

Architecture: W2V-BERT 2.0 encoder (learnable softmax-weighted sum of all 25
hidden states) -> MLP bridge (1024 -> 128) -> AASIST back-end with a ConvNeXt
encoder and 8 parallel heterogeneous graph-attention branches -> 2 logits
(index 0 = spoof, index 1 = bona fide).

The file is self-contained: the W2V-BERT 2.0 encoder is built from the config
stored in this repository, and all weights (encoder included) are loaded from
`model.safetensors`. Nothing else is downloaded.

Usage:
    from model import AASIST4
    model = AASIST4.from_pretrained("lab260/AASIST4").eval()
    out = model.predict("speech.wav")   # {'score': ..., 'label': 'bonafide' | 'spoof'}
"""

import math
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertConfig, Wav2Vec2BertModel

AudioLike = Union[str, torch.Tensor, np.ndarray]

SAMPLE_RATE = 16000
WINDOW_SIZE = 64600      # samples per scoring window (~4 s); shorter audio is looped
ENCODER_MAX_LEN = 64200  # samples actually passed to the feature extractor
DEFAULT_THRESHOLD = -0.8046875  # EER threshold on the pooled development sets (score = bona fide logit)


# --------------------------------------------------------------------------- #
# Front-end: W2V-BERT 2.0 with layer-weighted output
# --------------------------------------------------------------------------- #
class W2VBERT2WeightedEncoder(nn.Module):
    def __init__(self, w2v_bert_config: dict, feature_extractor_config: dict):
        super().__init__()
        self.model = Wav2Vec2BertModel(Wav2Vec2BertConfig(**w2v_bert_config))
        fe_cfg = {k: v for k, v in feature_extractor_config.items()
                  if k not in ("feature_extractor_type", "processor_class")}
        self.feature_extractor = SeamlessM4TFeatureExtractor(**fe_cfg)
        n_layers = self.model.config.num_hidden_layers + 1
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))

    def extract_feats(self, audio: torch.Tensor) -> dict:
        """(batch, samples) waveform -> W2V-BERT input features."""
        audio = audio[..., :ENCODER_MAX_LEN]
        if audio.ndim == 3:
            audio = audio.squeeze(1)
        raw_speech = [w.detach().float().cpu().numpy() for w in audio]
        out = self.feature_extractor(raw_speech=raw_speech, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        dtype = next(self.parameters()).dtype
        return {k: (v.to(dtype) if v.is_floating_point() else v).to(audio.device) for k, v in out.items()}

    def forward(self, inputs: dict) -> torch.Tensor:
        outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
        stack = torch.stack(outputs.hidden_states, dim=0)  # (layers, batch, time, dim)
        weights = torch.softmax(self.layer_logits[: stack.shape[0]], dim=0)
        return (weights.view(-1, 1, 1, 1) * stack).sum(dim=0)


class MLPBridge(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=128, output_dim=128, dropout=0.1, n_layers=1):
        super().__init__()
        layers = []
        for i in range(n_layers):
            layers += [nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim), nn.SELU(),
                       nn.Dropout(dropout) if dropout > 0 else nn.Identity()]
        layers += [nn.Linear(hidden_dim, output_dim), nn.Dropout(dropout) if dropout > 0 else nn.Identity()]
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


# --------------------------------------------------------------------------- #
# Back-end: AASIST with ConvNeXt encoder and 8 HS-GAL branches
# --------------------------------------------------------------------------- #
def _xavier_param(*size):
    p = nn.Parameter(torch.empty(*size))
    nn.init.xavier_normal_(p)
    return p


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, temperature=1.0):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.att_weight = _xavier_param(out_dim, 1)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(self, x):
        x = self.input_drop(x)
        n = x.size(1)
        xe = x.unsqueeze(2).expand(-1, -1, n, -1)
        att = torch.tanh(self.att_proj(xe * xe.transpose(1, 2)))
        att = F.softmax(torch.matmul(att, self.att_weight) / self.temp, dim=-2)
        x = self.proj_with_att(torch.matmul(att.squeeze(-1), x)) + self.proj_without_att(x)
        s = x.size()
        x = self.bn(x.view(-1, s[-1])).view(s)
        return self.act(x)


class HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, temperature=1.0):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        self.att_weight11 = _xavier_param(out_dim, 1)
        self.att_weight22 = _xavier_param(out_dim, 1)
        self.att_weight12 = _xavier_param(out_dim, 1)
        self.att_weightM = _xavier_param(out_dim, 1)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(self, x1, x2, master=None):
        n1, n2 = x1.size(1), x2.size(1)
        x = torch.cat([self.proj_type1(x1), self.proj_type2(x2)], dim=1)
        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)
        x = self.input_drop(x)
        att_map = self._derive_att_map(x, n1)
        # master node update
        att_m = torch.tanh(self.att_projM(x * master))
        att_m = F.softmax(torch.matmul(att_m, self.att_weightM) / self.temp, dim=-2)
        master = (self.proj_with_attM(torch.matmul(att_m.squeeze(-1).unsqueeze(1), x))
                  + self.proj_without_attM(master))
        # node update
        x = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x)) + self.proj_without_att(x)
        s = x.size()
        x = self.bn(x.view(-1, s[-1])).view(s)
        return x.narrow(1, 0, n1), x.narrow(1, n1, n2), master

    def _derive_att_map(self, x, n1):
        n = x.size(1)
        xe = x.unsqueeze(2).expand(-1, -1, n, -1)
        att = torch.tanh(self.att_proj(xe * xe.transpose(1, 2)))
        board = torch.zeros_like(att[:, :, :, 0]).unsqueeze(-1)
        board[:, :n1, :n1, :] = torch.matmul(att[:, :n1, :n1, :], self.att_weight11)
        board[:, n1:, n1:, :] = torch.matmul(att[:, n1:, n1:, :], self.att_weight22)
        board[:, :n1, n1:, :] = torch.matmul(att[:, :n1, n1:, :], self.att_weight12)
        board[:, n1:, :n1, :] = torch.matmul(att[:, n1:, :n1, :], self.att_weight12)
        return F.softmax(board / self.temp, dim=-2)


class GraphPool(nn.Module):
    def __init__(self, k: float, in_dim: int, p: float):
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=p) if p > 0 else nn.Identity()

    def forward(self, h):
        scores = self.sigmoid(self.proj(self.drop(h)))
        _, n_nodes, n_feat = h.size()
        _, idx = torch.topk(scores, max(int(n_nodes * self.k), 1), dim=1)
        return torch.gather(h * scores, 1, idx.expand(-1, -1, n_feat))


class HSGALBranch(nn.Module):
    """Three stacked heterogeneous graph-attention layers with residual sums."""

    def __init__(self, gat_dims, temperatures, pool_ratios):
        super().__init__()
        self.master = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.HtrgGAT_layer_ST1 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperatures[2])
        self.HtrgGAT_layer_ST2 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperatures[2])
        self.HtrgGAT_layer_ST3 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperatures[2])
        self.pool_hS = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.drop_way = nn.Dropout(0.2, inplace=True)

    def forward(self, out_t, out_s):
        out_T, out_S, master = self.HtrgGAT_layer_ST1(out_t, out_s, master=self.master)
        out_S, out_T = self.pool_hS(out_S), self.pool_hT(out_T)
        t2, s2, m2 = self.HtrgGAT_layer_ST2(out_T, out_S, master=master)
        t3, s3, m3 = self.HtrgGAT_layer_ST3(t2, s2, master=m2)
        return (self.drop_way(out_T + t2 + t3), self.drop_way(out_S + s2 + s3),
                self.drop_way(master + m2 + m3))


class ConvNeXtBlock(nn.Module):
    def __init__(self, in_channels, out_channels, first=False):
        super().__init__()
        self.first = first
        if not first:
            self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(2, 3), padding=(1, 1))
        self.selu = nn.SELU(inplace=True)
        self.ln1 = nn.LayerNorm(out_channels)
        self.dwconv = nn.Conv2d(out_channels, out_channels, kernel_size=7, padding=3, groups=out_channels)
        self.ln2 = nn.LayerNorm(out_channels)
        self.pwconv1 = nn.Conv2d(out_channels, out_channels * 4, kernel_size=1)
        self.gelu = nn.GELU()
        self.pwconv2 = nn.Conv2d(out_channels * 4, out_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(2, 3), padding=(0, 1))
        self.downsample = in_channels != out_channels
        if self.downsample:
            self.conv_downsample = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 3), padding=(0, 1))

    def forward(self, x):
        identity = x
        out = x if self.first else self.selu(self.bn1(x))
        out = self.conv1(out)
        out = self.ln1(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        out = self.dwconv(out)
        out = self.ln2(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        out = self.pwconv2(self.gelu(self.pwconv1(out)))
        out = self.conv2(out)
        if self.downsample:
            identity = self.conv_downsample(identity)
        return out + identity


class ConvNeXtEncoder(nn.Module):
    def __init__(self, filts):
        super().__init__()
        self.first_bn = nn.BatchNorm2d(1)
        self.first_bn1 = nn.BatchNorm2d(filts[4][1])
        self.selu = nn.SELU(inplace=True)
        self.enc = nn.Sequential(
            nn.Sequential(ConvNeXtBlock(filts[1][0], filts[1][1], first=True)),
            nn.Sequential(ConvNeXtBlock(filts[2][0], filts[2][1])),
            nn.Sequential(ConvNeXtBlock(filts[3][0], filts[3][1])),
            nn.Sequential(ConvNeXtBlock(filts[4][0], filts[4][1])),
            nn.Sequential(ConvNeXtBlock(filts[4][0], filts[4][1])),
            nn.Sequential(ConvNeXtBlock(filts[4][0], filts[4][1])),
        )

    def forward(self, x):
        x = x.transpose(1, 2).unsqueeze(1)
        x = self.selu(self.first_bn(F.max_pool2d(torch.abs(x), (3, 3))))
        x = self.enc(x)
        return self.selu(self.first_bn1(x))


class AASISTBackend(nn.Module):
    def __init__(self, filts, gat_dims, pool_ratios, temperatures, n_branches=8, n_frames=400):
        super().__init__()
        enc_channels = filts[-1][-1]
        self.drop = nn.Dropout(0.5, inplace=True)
        self.attention = nn.Sequential(
            nn.Conv2d(enc_channels, enc_channels * 2, kernel_size=(1, 1)),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(enc_channels * 2),
            nn.Conv2d(enc_channels * 2, enc_channels, kernel_size=(1, 1)),
        )
        self.pos_S = nn.Parameter(torch.randn(1, filts[0] // 3, enc_channels))
        self.pos_T = nn.Parameter(torch.randn(1, n_frames, filts[0]))
        self.GAT_layer_S = GraphAttentionLayer(enc_channels, gat_dims[0], temperatures[0])
        self.GAT_layer_T = GraphAttentionLayer(enc_channels, gat_dims[0], temperatures[1])
        self.n_branches = n_branches
        for i in range(1, n_branches + 1):
            setattr(self, f"branch{i}", HSGALBranch(gat_dims, temperatures, pool_ratios))
        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.out_layer = nn.Linear(5 * gat_dims[1], 2)
        self.enc = ConvNeXtEncoder(filts)

    def forward(self, x):
        x = x + self.pos_T[:, : x.size(1), :]
        x = self.enc(x)
        w = self.attention(x)
        e_S = torch.sum(x * F.softmax(w, dim=-1), dim=-1).transpose(1, 2) + self.pos_S
        out_S = self.pool_S(self.GAT_layer_S(e_S))
        e_T = torch.sum(x * F.softmax(w, dim=-2), dim=-2).transpose(1, 2)
        out_T = self.pool_T(self.GAT_layer_T(e_T))

        outs = [getattr(self, f"branch{i}")(out_T, out_S) for i in range(1, self.n_branches + 1)]
        out_T = torch.amax(torch.stack([o[0] for o in outs]), dim=0)
        out_S = torch.amax(torch.stack([o[1] for o in outs]), dim=0)
        master = torch.amax(torch.stack([o[2] for o in outs]), dim=0)

        hidden = torch.cat([
            torch.max(torch.abs(out_T), dim=1)[0], torch.mean(out_T, dim=1),
            torch.max(torch.abs(out_S), dim=1)[0], torch.mean(out_S, dim=1),
            master.squeeze(1),
        ], dim=1)
        return self.out_layer(self.drop(hidden))


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class AASIST4(
    nn.Module,
    PyTorchModelHubMixin,
    repo_url="https://github.com/lab260ai/AASIST4",
    pipeline_tag="audio-classification",
    tags=["audio", "anti-spoofing", "deepfake-detection", "aasist", "w2v-bert"],
):
    """W2V-BERT 2.0 (weighted layers) -> MLP bridge -> AASIST (ConvNeXt, 8 branches)."""

    def __init__(
        self,
        w2v_bert_config: dict,
        feature_extractor_config: dict,
        bridge: Optional[dict] = None,
        backend: Optional[dict] = None,
        threshold: float = DEFAULT_THRESHOLD,
        **kwargs,
    ):
        super().__init__()
        bridge = bridge or {}
        backend = backend or {}
        self.threshold = threshold
        self.ssl_encoder = W2VBERT2WeightedEncoder(w2v_bert_config, feature_extractor_config)
        self.bridge = MLPBridge(**bridge)
        self.aasist = AASISTBackend(**backend)

    # ---- core ------------------------------------------------------------ #
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform: pre-processed (batch, samples) tensor, see `preprocess`.

        Returns logits (batch, 2): index 0 = spoof, index 1 = bona fide.
        """
        feats = self.ssl_encoder(self.ssl_encoder.extract_feats(waveform))
        return self.aasist(self.bridge(feats))

    # ---- pre-processing --------------------------------------------------- #
    @staticmethod
    def load_audio(path: str) -> torch.Tensor:
        """Read a file as a mono 16 kHz float tensor of shape (samples,)."""
        import soundfile as sf
        import torchaudio

        try:
            audio, sr = sf.read(path, dtype="float32", always_2d=True)
            audio = torch.from_numpy(audio).T  # (channels, samples)
        except Exception:
            audio, sr = torchaudio.load(path)
        return AASIST4.to_mono_16k(audio, sr)

    @staticmethod
    def to_mono_16k(audio: torch.Tensor, sr: int) -> torch.Tensor:
        import torchaudio

        audio = torch.as_tensor(audio, dtype=torch.float32)
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        if sr != SAMPLE_RATE:
            audio = torchaudio.functional.resample(audio, sr, SAMPLE_RATE)
        return audio.squeeze(0)

    @staticmethod
    def preprocess(audio: torch.Tensor, window: str = "start") -> torch.Tensor:
        """Mono 16 kHz waveform (samples,) -> list of model windows (n, WINDOW_SIZE).

        Pre-emphasis (0.97) is applied, as in training. Audio shorter than one
        window is looped to WINDOW_SIZE. For longer audio:
          window="start"  -> the first window only (one forward pass),
          window="all"    -> windows with 50% overlap covering the whole file;
                             `score` averages their logits.
        """
        import torchaudio

        audio = torchaudio.functional.preemphasis(audio.unsqueeze(0)).squeeze(0)
        n = audio.shape[0]
        if n == 0:
            audio, n = torch.zeros(SAMPLE_RATE), SAMPLE_RATE
        if n < WINDOW_SIZE:
            reps = WINDOW_SIZE // n + 1
            return audio.repeat(reps)[:WINDOW_SIZE].unsqueeze(0)
        if window == "start":
            return audio[:WINDOW_SIZE].unsqueeze(0)
        if window == "all":
            hop = WINDOW_SIZE // 2
            starts = list(range(0, n - WINDOW_SIZE + 1, hop))
            if starts[-1] != n - WINDOW_SIZE:
                starts.append(n - WINDOW_SIZE)
            return torch.stack([audio[s:s + WINDOW_SIZE] for s in starts])
        raise ValueError(f"unknown window mode: {window}")

    # ---- convenience ------------------------------------------------------ #
    @torch.inference_mode()
    def score(
        self,
        audio: Union[AudioLike, Sequence[AudioLike]],
        sample_rate: int = SAMPLE_RATE,
        window: str = "start",
        batch_size: int = 16,
    ) -> Union[float, List[float]]:
        """Bona fide score (logit of class 1); higher = more likely genuine.

        `audio` is a file path, a waveform (samples,) or (channels, samples)
        at `sample_rate`, or a list/tuple of those (returns a list).
        """
        single = not isinstance(audio, (list, tuple))
        items = [audio] if single else list(audio)
        device = next(self.parameters()).device
        windows, owner = [], []
        for i, item in enumerate(items):
            wav = self.load_audio(item) if isinstance(item, str) else self.to_mono_16k(item, sample_rate)
            w = self.preprocess(wav, window=window)
            windows.extend(w)
            owner.extend([i] * len(w))
        logits = []
        for s in range(0, len(windows), batch_size):
            batch = torch.stack(windows[s:s + batch_size]).to(device)
            logits.append(self(batch)[:, 1].float().cpu())
        logits, owner = torch.cat(logits), torch.tensor(owner)
        scores = [logits[owner == i].mean().item() for i in range(len(items))]
        return scores[0] if single else scores

    def predict(self, audio, sample_rate: int = SAMPLE_RATE, threshold: Optional[float] = None,
                window: str = "start"):
        """Like `score`, plus a label: 'bonafide' if score >= threshold else 'spoof'."""
        thr = self.threshold if threshold is None else threshold
        scores = self.score(audio, sample_rate=sample_rate, window=window)
        wrap = lambda s: {"score": s, "label": "bonafide" if s >= thr else "spoof"}
        return wrap(scores) if isinstance(scores, float) else [wrap(s) for s in scores]
