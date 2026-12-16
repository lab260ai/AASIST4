# AASIST4 throughput

Measured 2026-11-30 on an idle **NVIDIA RTX 6000 Ada Generation** (48 GB) with an AMD EPYC 9575F host,
torch 2.7.0+cu128 and onnxruntime 1.23.2. Every utterance is one 64,600-sample window (4.04 s of audio).
That is what `model.score(window="start")` computes, so a long file costs the same as a 4-second one.
Run `python benchmarks/benchmark_throughput.py` to reproduce; raw numbers are in `throughput.json`.

"RTF ×" = seconds of audio processed per wall-clock second.

## Network only (precomputed features, GPU)

W2V-BERT 2.0 + bridge + AASIST back-end. utt/s:

| Batch | PyTorch fp32 | PyTorch fp16 autocast | PyTorch bf16 autocast | ONNX Runtime fp32 | ONNX Runtime TF32 |
|---:|---:|---:|---:|---:|---:|
| 1 | 45.8 | 45.9 | 44.3 | 25.8 | 59.9 |
| 8 | 71.1 | 224.5 | 225.1 | 82.8 | 156.6 |
| 32 | 73.2 | 223.7 | **239.7** | 87.5 | 146.9 |
| 64 | 74.2 | 221.7 | 231.6 | 80.2 | 141.9 |
| 128 | 70.2 | 202.7 | 210.1 | 79.3 | 132.9 |

- **fp32** is the reference. TF32 is off for PyTorch and for the ONNX Runtime fp32 column.
- **fp16 and bf16 give about 3× fp32.** On J-SPAW_LA, fp16 scores have Spearman 0.99996 against fp32, the max logit difference is 0.07, and EER is unchanged.
- **ONNX Runtime** numbers use `onnx/aasist4.onnx` with the CUDA execution provider and the option `cudnn_conv1d_pad_to_nc1d=1`. Without that option, W2V-BERT's depthwise 1-D convolutions get a very slow cuDNN algorithm at small batch sizes (about 1 utt/s at batch 1). `onnx/onnx_inference.py` sets the option for you. ONNX Runtime's CUDA default is TF32 on (`use_tf32=1`). `onnx_inference.py` turns it off, so it matches PyTorch fp32 within 1e-5; pass `--tf32` for the faster column (logits differ by about 1e-2).
- Throughput peaks at batch 32–64.

## Feature extraction (CPU)

The SeamlessM4T log-mel step is numpy code in `transformers` and is not part of the ONNX graph. It costs
2.97 ms per utterance on one CPU core (337 utt/s). At fp16 speeds, one core per GPU is not enough: run it in
a few worker processes (about 1 per 300 utt/s needed), or it becomes the bottleneck.

## End to end, single process

Batch 64: window, features on one CPU core, then the GPU network (`model.forward`):

| Precision | utt/s | RTF × |
|---|---:|---:|
| fp32 | 61.6 | 249 |
| fp16 autocast | 135.2 | 547 |

## At scale (full evaluation run, 2026-11-30)

All 26 datasets of the Speech Anti-Spoofing Arena manifest, 4,719,408 utterances. Setup: fp32 PyTorch, batch 128,
feature extraction in 6 worker processes per GPU, one process per GPU on 7× RTX 6000 Ada.

- **Per GPU:** 72–94 utt/s (≈ 300–380× real time), with audio decoding running in parallel.
- **Whole run:** about 2.6 h of wall time on 7 GPUs.
