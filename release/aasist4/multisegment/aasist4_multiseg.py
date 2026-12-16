"""AASIST4 multi-segment scoring: the mean bona fide logit over 32 random 64,600-sample windows per clip.

Protocol (single source of truth: the Arena wrapper below and the batch driver both use `windows`):
  * input: float32 mono 16 kHz audio (what the Arena runner passes to score_batch)
  * window starts: 32 distinct random starts in [0, len - 64600], drawn with
      rng = numpy.random.default_rng([20261004, int.from_bytes(sha256(audio.astype('<f4').tobytes())[:8], 'little')])
      rng.choice(len - 64600 + 1, 32, replace=False)   (fewer valid starts -> a random permutation repeated)
    The seed comes from the audio itself, so any re-run on the same audio picks the same windows.
  * pre-emphasis 0.97 over the whole clip (as model.py does), then the windows are cut; clips shorter than one
    window are looped to 64,600 samples (all 32 windows identical, computed once)
  * W2V-BERT features on the first 64,200 samples of each window; bf16 weights + bf16 autocast
  * score = mean over the 32 windows of logits[:, 1] (bona fide); higher = more likely genuine
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

WINDOW, ENC, SR, N_WINDOWS, SEED = 64600, 64200, 16000, 32, 20261004


def audio_seed(audio: np.ndarray) -> int:
    return int.from_bytes(hashlib.sha256(np.ascontiguousarray(audio, dtype="<f4").tobytes()).digest()[:8], "little")


def window_starts(audio: np.ndarray) -> np.ndarray:
    n = len(audio)
    if n <= WINDOW:
        return np.zeros(N_WINDOWS, dtype=np.int64)
    rng = np.random.default_rng([SEED, audio_seed(audio)])
    m = n - WINDOW + 1
    st = rng.choice(m, N_WINDOWS, replace=False) if m >= N_WINDOWS else np.resize(rng.permutation(m), N_WINDOWS)
    return st.astype(np.int64)


def windows(audio: np.ndarray):
    """-> (unique windows (u, 64600) float32, starts (32,), inverse (32,) mapping each start to its unique window)"""
    y = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(y) == 0:
        y = np.zeros(SR, dtype=np.float32)  # model.py's convention for empty input
    st = window_starts(y)
    y = np.concatenate([y[:1], y[1:] - 0.97 * y[:-1]]).astype(np.float32)  # torchaudio.functional.preemphasis
    if len(y) < WINDOW:
        y = np.tile(y, WINDOW // len(y) + 1)[:WINDOW]
    uniq, inv = np.unique(st, return_inverse=True)
    return np.stack([y[s:s + WINDOW] for s in uniq]), st, inv


# ------------------------------------------------------------------------------------------- Arena wrapper
_FE = None


def _fe_init(cfg):
    global _FE
    from transformers import SeamlessM4TFeatureExtractor
    _FE = SeamlessM4TFeatureExtractor(**cfg)


def _features(win):
    return _FE(raw_speech=list(win[:, :ENC]), sampling_rate=SR, return_tensors="np")["input_features"]


try:
    from speech_spoof_bench.model import AntiSpoofingModel
except ImportError:  # usable without the benchmark package
    AntiSpoofingModel = object

_SELF = sys.modules[__name__]


class AASIST4MultiSegment(AntiSpoofingModel):
    """speech-spoof-bench wrapper. Env: AASIST4_FE_WORKERS (default 6) feature-extraction processes."""
    name = "AASIST4"
    expected_sample_rate = 16000
    batch_size = 4  # clips per call; up to 128 windows per forward

    def load(self) -> None:
        import torch
        from model import AASIST4
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = AASIST4.from_pretrained(HERE).eval().to(torch.bfloat16).to(self.device)
        fe = self.net.ssl_encoder.feature_extractor
        cfg = {k: getattr(fe, k) for k in ("feature_size", "num_mel_bins", "padding_value", "sampling_rate",
                                           "stride", "padding_side", "return_attention_mask")}
        n = int(os.environ.get("AASIST4_FE_WORKERS", "6"))
        self.pool = mp.get_context("spawn").Pool(n, initializer=_fe_init, initargs=(cfg,)) if n > 0 else None
        if self.pool is None:
            _fe_init(cfg)

    def forward_features(self, feats: np.ndarray, batch: int = 64) -> np.ndarray:
        """(u, 200, 160) features -> (u, 2) float32 logits [spoof, bona fide]."""
        torch = self.torch
        outs = []
        with torch.inference_mode():
            for i in range(0, len(feats), batch):
                x = torch.from_numpy(np.ascontiguousarray(feats[i:i + batch])).to(self.device).to(torch.bfloat16)
                mask = torch.ones(x.shape[:2], dtype=torch.long, device=self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    h = self.net.ssl_encoder({"input_features": x, "attention_mask": mask})
                    outs.append(self.net.aasist(self.net.bridge(h)).float())
        return torch.cat(outs).cpu().numpy()

    def score_batch(self, audios, srs):
        per = [windows(a) for a in audios]
        sys.modules.setdefault(__name__, _SELF)
        wins = [w for w, _, _ in per]
        feats = list(self.pool.map(_features, wins)) if self.pool is not None else [_features(w) for w in wins]
        logits = self.forward_features(np.concatenate(feats))
        out, o = [], 0
        for (w, st, inv) in per:
            u = len(w)
            out.append(float(logits[o:o + u][inv][:, 1].mean()))
            o += u
        return out

    def unload(self) -> None:
        if getattr(self, "pool", None) is not None:
            self.pool.terminate()
        self.net = None
