"""Measure AASIST4 inference throughput on one GPU, then write benchmarks/throughput.{json,md}.

    CUDA_VISIBLE_DEVICES=1 python benchmarks/benchmark_throughput.py
    python benchmarks/benchmark_throughput.py --batch-sizes 1 16 64 --iters 20 --skip-onnx

Every row times one 64,600-sample window (about 4.04 s of audio) per utterance, which is what
model.score(window="start") runs. Reported:
  * network: the GPU part only. W2V-BERT 2.0 + bridge + AASIST back-end on precomputed features,
    via PyTorch fp32 / fp16 / bf16 (torch.autocast) and ONNX Runtime CUDA EP fp32 (onnx/aasist4.onnx).
  * features_cpu: the SeamlessM4T log-mel step (numpy, transformers) on one CPU core.
  * end_to_end_1proc: window -> features -> network in one Python process (no parallel feature workers).
Throughput is in utterances/s and as a real-time factor (audio seconds per wall second).
Run it on an otherwise idle GPU.
"""
import argparse
import datetime
import json
import os
import platform
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from model import AASIST4, ENCODER_MAX_LEN, WINDOW_SIZE  # noqa: E402

AUDIO_S = WINDOW_SIZE / 16000


def timeit(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 64, 128])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--skip-onnx", action="store_true")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda"
    m = AASIST4.from_pretrained(ROOT).eval().to(dev)
    fe = m.ssl_encoder.feature_extractor
    rng = np.random.default_rng(0)
    wav = rng.standard_normal((max(a.batch_sizes + [64]), WINDOW_SIZE)).astype(np.float32) * 0.1
    rows = []

    def add(kind, backend, precision, bs, sec):
        rows.append({"kind": kind, "backend": backend, "precision": precision, "batch": bs,
                     "ms_per_batch": round(sec * 1e3, 2), "utt_per_s": round(bs / sec, 1),
                     "rtf_x": round(bs * AUDIO_S / sec, 1)})
        print(rows[-1], flush=True)

    # CPU feature extraction, single core
    torch.set_num_threads(1)
    t = time.perf_counter()
    n = 64
    fe(raw_speech=list(wav[:n, :ENCODER_MAX_LEN]), sampling_rate=16000, return_tensors="np")
    sec = (time.perf_counter() - t) / n
    rows.append({"kind": "features_cpu", "backend": "numpy (transformers SeamlessM4TFeatureExtractor)",
                 "precision": "fp32", "batch": 1, "ms_per_utt": round(sec * 1e3, 2),
                 "utt_per_s": round(1 / sec, 1), "rtf_x": round(AUDIO_S / sec, 1)})
    print(rows[-1], flush=True)

    for bs in a.batch_sizes:
        f = fe(raw_speech=list(wav[:bs, :ENCODER_MAX_LEN]), sampling_rate=16000, return_tensors="pt")
        x, mask = f["input_features"].to(dev), f["attention_mask"].to(dev)
        for prec, dt in (("fp32", None), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
            def run():
                with torch.inference_mode(), torch.autocast("cuda", dtype=dt, enabled=dt is not None):
                    m.aasist(m.bridge(m.ssl_encoder({"input_features": x, "attention_mask": mask})))
            try:
                add("network", "pytorch", prec + ("" if dt is None else " autocast"), bs, timeit(run, a.iters))
            except torch.cuda.OutOfMemoryError:
                print("OOM", prec, bs)
            torch.cuda.empty_cache()

    if not a.skip_onnx:
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # CUDA libs from the nvidia-* wheels torch already uses
        for tf32 in (0, 1):
            sess = ort.InferenceSession(os.path.join(ROOT, "onnx", "aasist4.onnx"),
                                        providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": tf32,
                                                                        "cudnn_conv1d_pad_to_nc1d": 1}),
                                                   "CPUExecutionProvider"])
            assert "CUDAExecutionProvider" in sess.get_providers()
            for bs in a.batch_sizes:
                f = fe(raw_speech=list(wav[:bs, :ENCODER_MAX_LEN]), sampling_rate=16000, return_tensors="np")
                feed = {"input_features": f["input_features"].astype(np.float32),
                        "attention_mask": f["attention_mask"].astype(np.int64)}
                add("network", "onnxruntime CUDA EP (onnx/aasist4.onnx)", "tf32" if tf32 else "fp32", bs,
                    timeit(lambda: sess.run(None, feed), a.iters, warmup=5))
            del sess

    # end to end in one process: preprocess + CPU features + GPU network (what model.score does, batched)
    for prec, dt in (("fp32", None), ("fp16 autocast", torch.float16)):
        bs = 64
        def e2e():
            w = torch.from_numpy(wav[:bs]).to(dev)
            with torch.inference_mode(), torch.autocast("cuda", dtype=dt, enabled=dt is not None):
                m(w)
        add("end_to_end_1proc", "pytorch model.forward (features on 1 CPU core)", prec, bs, timeit(e2e, 5, 1))

    gpu = torch.cuda.get_device_name(0)
    res = {"model": "lab260/AASIST4", "date": datetime.date.today().isoformat(), "gpu": gpu,
           "cpu": platform.processor() or platform.machine(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "window_samples": WINDOW_SIZE, "audio_seconds_per_utt": AUDIO_S,
           "tf32": False, "rows": rows}
    try:
        import onnxruntime
        res["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        pass
    json.dump(res, open(os.path.join(HERE, "throughput.json"), "w"), indent=2)
    print("wrote", os.path.join(HERE, "throughput.json"))


if __name__ == "__main__":
    main()
