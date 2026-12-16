"""Score audio with the ONNX export of AASIST4, using onnxruntime and no torch.

    pip install onnxruntime-gpu "transformers>=4.38" soundfile scipy numpy   # or onnxruntime for CPU only
    python onnx/onnx_inference.py speech.wav other.flac
    python onnx/onnx_inference.py path/to/dir --out scores.csv --providers CUDAExecutionProvider

The pipeline is the same as `model.py` with window="start":
  mono -> 16 kHz -> pre-emphasis 0.97 -> first 64,600 samples (shorter audio looped)
  -> SeamlessM4T log-mel features on the first 64,200 -> ONNX network -> logits[:, 1] = bona fide score.
Only resampling differs: model.py uses torchaudio's resampler and this script uses scipy's
resample_poly, so audio that is not already 16 kHz can score slightly differently. Columns:
path, score, label (label = bonafide if score >= threshold from config.json).
"""
import argparse
import csv
import json
import os
import sys
from math import gcd

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SR, WINDOW, ENC = 16000, 64600, 64200
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a")


def load_16k(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        g = gcd(int(sr), SR)
        y = resample_poly(y, SR // g, int(sr) // g)
    return y.astype(np.float32)


def window(y):
    y = np.concatenate([y[:1], y[1:] - 0.97 * y[:-1]]).astype(np.float32) if len(y) else np.zeros(SR, np.float32)
    if len(y) < WINDOW:
        y = np.tile(y, WINDOW // len(y) + 1)
    return y[:WINDOW]


class AASIST4ONNX:
    def __init__(self, onnx_path=os.path.join(HERE, "aasist4.onnx"), providers=None, tf32=False):
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):  # CUDA/cuDNN from the nvidia-* pip wheels, if installed (ORT >= 1.21)
            try:
                ort.preload_dlls()
            except Exception:  # noqa: BLE001
                pass
        from transformers import SeamlessM4TFeatureExtractor
        cfg = json.load(open(os.path.join(ROOT, "preprocessor_config.json")))
        self.fe = SeamlessM4TFeatureExtractor(**{k: v for k, v in cfg.items()
                                                 if k not in ("feature_extractor_type", "processor_class")})
        self.threshold = json.load(open(os.path.join(ROOT, "config.json"))).get("threshold", 0.0)
        if not providers:  # CUDA if available, else CPU (TensorRT EP only when asked: it needs its own libraries)
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        # W2V-BERT's depthwise 1-D convs get a very slow cuDNN algorithm at small batch unless padded to 2-D
        # use_tf32=0 keeps full fp32 (ORT's CUDA default is TF32: ~1.7x faster, logits differ by ~1e-2)
        cuda_opts = {"cudnn_conv1d_pad_to_nc1d": 1, "use_tf32": int(tf32)}
        providers = [("CUDAExecutionProvider", cuda_opts) if p == "CUDAExecutionProvider" else p
                     for p in providers]
        self.sess = ort.InferenceSession(onnx_path, providers=providers)

    def score_waveforms(self, waves16k):
        w = [window(np.asarray(y, np.float32))[:ENC] for y in waves16k]
        f = self.fe(raw_speech=w, sampling_rate=SR, return_tensors="np")
        out = self.sess.run(None, {"input_features": f["input_features"].astype(np.float32),
                                   "attention_mask": f["attention_mask"].astype(np.int64)})[0]
        return out[:, 1].tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--onnx", default=os.path.join(HERE, "aasist4.onnx"))
    ap.add_argument("--providers", nargs="*", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--tf32", action="store_true", help="allow TF32 on CUDA (faster, slightly less exact)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = []
    for p in a.inputs:
        if os.path.isdir(p):
            for r, _, ns in os.walk(p):
                files += [os.path.join(r, n) for n in sorted(ns) if n.lower().endswith(AUDIO_EXT)]
        else:
            files.append(p)
    m = AASIST4ONNX(a.onnx, a.providers, tf32=a.tf32)
    out = open(a.out, "w", newline="") if a.out else sys.stdout
    wr = csv.writer(out)
    wr.writerow(["path", "score", "label"])
    for i in range(0, len(files), a.batch_size):
        ch = files[i:i + a.batch_size]
        for p, s in zip(ch, m.score_waveforms([load_16k(f) for f in ch])):
            wr.writerow([p, f"{s:.4f}", "bonafide" if s >= m.threshold else "spoof"])
    if a.out:
        out.close()


if __name__ == "__main__":
    main()
