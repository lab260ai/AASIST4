<p align="center">
  <img src="assets/banner.png" alt="AASIST4: speech anti-spoofing that generalises" width="100%">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.23279"><img src="https://img.shields.io/badge/arXiv-2612.23279-b31b1b?logo=arxiv" alt="arXiv"></a>
  <a href="https://huggingface.co/lab260/AASIST4"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-lab260%2FAASIST4-ffcc4d" alt="Model on Hugging Face"></a>
  <a href="https://huggingface.co/collections/bitmanagerai-speech-lab/aasist4"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Collection-AASIST4-ffcc4d" alt="Collection"></a>
  <a href="https://bitmanagerai-speech-lab.github.io/aasist4_release/"><img src="https://img.shields.io/badge/Project-page-1240e0" alt="Project page"></a>
  <a href="https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena"><img src="https://img.shields.io/badge/%F0%9F%8F%86%20Speech%20Anti--Spoofing-Arena-ff5a36" alt="Speech Anti-Spoofing Arena"></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.23279/leaderboard-badge-link?eval=53466"><img src="https://paperswithcode.co/api/v1/papers/2612.23279/leaderboard-badge.svg?eval=53466&live=1" alt="Papers with Code: SOTA on ASVspoof 2019 LA"></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.23279/leaderboard-badge-link?eval=53467"><img src="https://paperswithcode.co/api/v1/papers/2612.23279/leaderboard-badge.svg?eval=53467&live=1" alt="Papers with Code: SOTA on ASVspoof 5"></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.23279/leaderboard-badge-link?eval=53468"><img src="https://paperswithcode.co/api/v1/papers/2612.23279/leaderboard-badge.svg?eval=53468&live=1" alt="Papers with Code: SOTA on ASVspoof 2021 DF"></a>
  <br>
  <img src="https://img.shields.io/badge/python-3.10-3776ab?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/config-Hydra-89b8cd" alt="Hydra">
  <img src="https://img.shields.io/badge/training-Accelerate%20%2B%20FSDP-555" alt="Accelerate + FSDP">
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey" alt="License: CC BY-NC 4.0"></a>
</p>

<p align="center">
  <b>Training, evaluation and inference code for AASIST4</b> and for the controlled study behind it:<br>
  80+ trained models, 15 test benchmarks, 26,000 hours of training audio and an open arena of 76 systems.
</p>

---

AASIST4 decides whether a speech recording is **genuine (bona fide) or synthetic (spoof)**. It pairs the
**W2V-BERT 2.0** speech encoder with a scaled **AASIST** graph back-end, and it is built to keep working on new
generators, languages and recording channels.

- **4.05% pooled EER over 15 public test sets**: the best released detector scored on all of them reaches 16.29%.
- **3.44% vs 10.34%** pooled EER on the nine test sets that every system was scored on and none was trained on.
- **Lowest error on 16 of 20 test sets**, from one 4-second window per recording.
- Trained on **26,000 hours** from 42 sources in more than 40 languages; **581 M parameters**.

This repository holds everything used for the technical report: the Hydra/Accelerate training stack, 40+ model
configurations (SSL encoders × back-ends), the data pipeline with codec and noise augmentation, per-dataset and
multi-window evaluation, wrappers for released baselines, and the experiment runners for each study.

## 📰 News

- **2026-12** The technical report is on arXiv: [2612.23279](https://arxiv.org/abs/2612.23279). Model weights, ONNX export and
  evaluation scores are on [Hugging Face](https://huggingface.co/lab260/AASIST4).

## 📑 Contents

- [Quickstart: score audio](#-quickstart-score-audio)
- [Results](#-results)
- [Architecture](#-architecture)
- [Repository layout](#-repository-layout)
- [Installation](#-installation)
- [Training](#-training)
- [Evaluation](#-evaluation)
- [Reproducing the studies](#-reproducing-the-studies)
- [Released models and datasets](#-released-models-and-datasets)
- [Citation](#-citation)
- [License](#-license)

## 🚀 Quickstart: score audio

You don't need the training stack to use the released model. `release/aasist4/` is a self-contained package
(the same files as the Hugging Face repository).

```bash
pip install torch torchaudio "transformers>=4.38" huggingface_hub safetensors soundfile numpy
```

```python
import sys
sys.path.insert(0, "release/aasist4")
from model import AASIST4

model = AASIST4.from_pretrained("lab260/AASIST4").eval()   # add .cuda() for GPU

model.predict("speech.wav")
# {'score': 3.27, 'label': 'bonafide'}

model.predict(["a.wav", "b.flac"])               # several files
model.score(waveform, sample_rate=44100)         # torch.Tensor / np.ndarray input
model.predict("long.wav", window="all")          # average over the whole recording
```

From the command line, writing a CSV:

```bash
python release/aasist4/inference.py path/to/audio_dir_or_file --out scores.csv --device cuda
```

The score is the bona fide logit; higher means more likely genuine. `predict` labels a clip `bonafide` when
`score >= -0.8046875`, the equal-error-rate threshold on the pooled development sets. Thresholds shift between
domains, so calibrate on your own data when you can.

<details>
<summary><b>ONNX, throughput and 32-window scoring</b></summary>

| Task | Script |
|:---|:---|
| Export to ONNX and check against PyTorch | [`release/aasist4/onnx/export_onnx.py`](release/aasist4/onnx/export_onnx.py) |
| Score with onnxruntime, no torch | [`release/aasist4/onnx/onnx_inference.py`](release/aasist4/onnx/onnx_inference.py) |
| Measure GPU throughput | [`release/aasist4/benchmarks/benchmark_throughput.py`](release/aasist4/benchmarks/benchmark_throughput.py) ([results](release/aasist4/benchmarks/throughput.md)) |
| Mean over 32 random windows (Arena wrapper) | [`release/aasist4/multisegment/aasist4_multiseg.py`](release/aasist4/multisegment/aasist4_multiseg.py) |

These scripts expect the model files next to them. Run them from a copy of the Hugging Face repository:
`huggingface-cli download lab260/AASIST4 --local-dir AASIST4`. On an RTX 6000 Ada the network scores about
240 four-second windows per second in bf16.

</details>

## 📊 Results

<p align="center">
  <img src="assets/comparison_radar.png" alt="Per-test-set comparison radar" width="62%"><br>
  <sub><b>Per test set:</b> the 15 test sets, the five additional benchmarks and LRLspoof. The radial axis is EER, from 50% at the
  centre to 0% at the rim, so a larger polygon is better. AASIST4 (blue) is shown with 32 test-time windows; released systems skip the
  sets they were trained on.</sub>
</p>

EER (%), lower is better; the best value in each row is in bold.

**15 test sets**

| Test set | Lang. | **AASIST4** | AntiDeepfake<br>2B NDA † | DF Arena<br>1B † | DF Arena<br>500M † | AntiDeepfake<br>2B † | XLSR-<br>SLS | XLSR-<br>TCM | Wav2Vec2-<br>AASIST | Nes2Net |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ASVspoof 2019 LA | 🇬🇧 | **0.05** | n/a | 1.06 | 1.19 | n/a | 0.23 | 0.15 | 0.15 | 18.60 |
| ASVspoof 5 | 🇬🇧 | 10.34 | n/a | 17.34 | 13.43 | n/a | 17.69 | 19.51 | 20.00 | **7.47** |
| ADD 2022 eval | 🇨🇳 | **8.09** | 19.88 | 22.21 | 24.16 | 22.50 | 33.95 | 35.25 | 38.45 | 30.24 |
| ADD 2022 R1 | 🇨🇳 | **0.54** | 1.69 | 1.12 | 1.97 | 2.38 | 14.39 | 16.95 | 20.63 | 19.77 |
| ADD 2022 R2 | 🇨🇳 | **0.55** | 1.64 | 2.20 | 2.77 | 2.21 | 15.74 | 17.69 | 21.47 | 19.37 |
| ADD 2023 R1 | 🇨🇳 | **0.97** | 3.43 | 5.09 | 7.44 | 4.03 | 19.37 | 21.91 | 19.94 | 38.34 |
| ADD 2023 R2 | 🇨🇳 | **3.96** | 8.02 | 11.56 | 12.32 | 7.27 | 21.10 | 18.63 | 23.49 | 43.89 |
| CD-ADD | 🇬🇧 | **0.00** | n/a | 1.72 | 2.46 | n/a | 3.85 | 7.12 | 3.58 | 1.79 |
| DFADD | 🇬🇧 | **0.00** | n/a | **0.00** | **0.00** | n/a | 7.44 | 9.83 | 12.29 | 23.84 |
| EmoFake | 🇬🇧 | **0.01** | 1.83 | 1.89 | 2.61 | 1.95 | 0.60 | 1.09 | 4.65 | 0.50 |
| In-the-Wild | 🇬🇧 | 0.98 | 2.99 | **0.90** | 1.87 | 2.81 | 7.45 | 7.77 | 8.31 | 23.93 |
| LibriSeVoc | 🇬🇧 | **0.08** | n/a | n/a* | n/a* | n/a | 1.86 | 2.55 | 2.68 | 7.21 |
| SONAR | 🇬🇧 | 1.14 | n/a | **1.07** | 2.13 | n/a | 24.14 | 29.12 | 28.37 | 28.73 |
| VoiceWukong | 🇬🇧 🇨🇳 | **4.51** | 13.59 | 14.69 | 18.79 | 20.49 | 16.97 | 15.86 | 18.18 | 34.08 |
| RUHRD (ours) | 🇷🇺 | **0.98** | 1.59 | 2.27 | 5.47 | 2.58 | 38.85 | 43.72 | 34.96 | 45.74 |
| **Pooled, 15** |  | **4.05** | n/a | n/a | n/a | n/a | 16.29 | 17.19 | 18.93 | 22.70 |
| **Mean, 15** |  | **2.15** | n/a | n/a | n/a | n/a | 14.91 | 16.48 | 17.14 | 22.90 |
| **Pooled, shared 9** |  | **3.44** | 10.34 | 11.32 | 14.08 | 15.12 | 19.69 | 20.23 | 22.43 | 28.98 |
| **Mean, shared 9** |  | **2.29** | 6.07 | 6.88 | 8.60 | 7.36 | 18.71 | 19.87 | 21.12 | 28.43 |

<sub>One 4.04 s window per utterance on the same trials. † Scored by the pipeline of the
<a href="https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena">Speech Anti-Spoofing Arena</a>;
n/a*: the detector was trained on this set, so the Arena excludes it; n/a: the Arena does not run the detector on this set, because its training data includes the set's corpus (AntiDeepfake trained on the evaluation splits too). DF Arena was trained on the train splits of ASVspoof 2019, ASVspoof 5 and DFADD, so its scores on their evaluation splits are reported. NDA: trained without data augmentation. R1, R2: rounds 1 and 2.
Pooled: one EER over all trials; mean: the average of the per-set EERs; shared 9: the nine sets that every system was scored on
and none was trained on. The technical report compares fifteen released detectors.</sub>

**Additional benchmarks and LRLspoof**

| Benchmark | Lang. | **AASIST4** | AntiDeepfake<br>2B NDA † | DF Arena<br>1B † | DF Arena<br>500M † | AntiDeepfake<br>2B † | XLSR-<br>SLS | XLSR-<br>TCM | Wav2Vec2-<br>AASIST | Nes2Net |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RuASD (ours) | 🇷🇺 | **1.26** | 2.69 | 6.27 | 6.49 | 2.17 | 15.50 | 17.94 | 24.04 | 19.93 |
| RuASD-Hard (ours) | 🇷🇺 | **6.94** | 19.13 | 23.96 | 24.09 | 19.75 | 28.57 | 37.50 | 32.12 | 33.91 |
| EchoOfDysarthria (ours) | 🇬🇧 🇷🇺 🇨🇳 | **1.56** | 11.83 | 15.96 | 24.82 | 8.98 | 36.29 | 32.68 | 37.51 | 38.59 |
| ArA-DF 2026 T1<br><sub>🇸🇦 🇪🇬 🇹🇳 🇯🇴 🇱🇧 🇲🇦 🇲🇷 🇸🇾 🇩🇿 🇮🇶 🇦🇪 🇵🇸 🇱🇾 🇴🇲 🇰🇼 🇶🇦 🇾🇪 🇧🇭 + MSA</sub> | 🌍 19 | 4.72 | 5.57 | **4.00** | 8.70 | 5.97 | 39.19 | 30.15 | 49.40 | 34.50 |
| ArA-DF 2026 T2<br><sub>🇸🇦 🇪🇬 🇮🇶 🇦🇪 🇴🇲 🇶🇦 🇰🇼 🇾🇪 🇧🇭 + MSA</sub> | 🌍 10 | **5.45** | 10.34 | 13.48 | 17.99 | 10.94 | 36.74 | 34.10 | 64.39 | 40.38 |
| **Mean, 5 additional** |  | **3.98** | 9.91 | 12.73 | 16.42 | 9.56 | 31.26 | 30.47 | 41.49 | 33.46 |
| LRLspoof, 1 − SRR (ours) | 🌐 66 | **0.20** | 0.32 | 0.45 | 1.61 | 0.47 | 19.68 | 24.36 | 28.06 | 25.27 |

<sub>Every system, AASIST4 included, scored by the Arena pipeline. Among all 62 published Arena systems, AASIST4 is best on four of
the five additional benchmarks; on LRLspoof the best is Wav2Vec2-Large AntiDeepfake (0.06%). LRLspoof is spoof-only: the share of
fakes accepted at each system's EER threshold on DeepVoice. ArA-DF 2026 (T1, T2: tracks 1 and 2) is a challenge by
<a href="https://huggingface.co/datasets/ArabicSpeech/ArA-DF-2026">ArabicSpeech</a>, not our dataset; flags show its country-level
dialects, plus Modern Standard Arabic (MSA). Averaging 32 random windows, AASIST4 reaches 1.22, 5.61, 1.24, 3.75 and 4.48% on the
five additional benchmarks.</sub>

<details>
<summary><b>Robustness to degradations</b> (VoiceWukong)</summary>
<p align="center">
  <img src="assets/robustness.png" alt="EER under degradations" width="90%"><br>
  <sub>EER on VoiceWukong under resampling, volume, fades, environmental and Gaussian noise, and time stretching. AASIST4
  stays below the four released systems we ran under every condition.</sub>
</p>
</details>

<details>
<summary><b>Averaging several windows</b></summary>
<p align="center">
  <img src="assets/multiseg.png" alt="Gain from averaging windows" width="90%"><br>
  <sub>Change in test EER when the logits of N random 4.04 s windows are averaged, for AASIST4 and two OmniASR front-ends.
  With 32 windows, AASIST4's pooled EER over the 15 test sets drops from 4.05% to 3.88%.</sub>
</p>
</details>

## 🧠 Architecture

<p align="center">
  <img src="assets/aasist4_arch.png" alt="AASIST4 architecture" width="100%"><br>
  <sub>(a) W2V-BERT 2.0 with a learnable weighted sum of all 25 hidden states → MLP bridge (1024 → 128) → six ConvNeXt
  blocks → spectral and temporal graph attention → <b>8 parallel HS-GAL branches</b>, combined by element-wise max → linear read-out.
  (b) One HS-GAL branch. (c) One ConvNeXt block. Orange: new compared with AASIST.</sub>
</p>

| Component | Details |
|:---|:---|
| Front-end | W2V-BERT 2.0 (Conformer × 24), fine-tuned, softmax-weighted sum of 25 layers |
| Bridge | MLP 1024 → 128 → 128, SELU, dropout 0.1 |
| Back-end | AASIST: ConvNeXt encoder (6 blocks), GAT + graph pooling, 8 × 3-layer HS-GAL branches |
| Output | 2 logits (spoof, bona fide); score = bona fide logit |
| Size | 581 M parameters (2.3 GB, fp32) |
| Training | Cross-entropy, AdamW 1e-5, cosine schedule, batch 192, best checkpoint at 312k steps, 6 × A100 (1,236 GPU-hours) |
| Config | [`configs/model/aasist4_w2vbert_weighted.yaml`](configs/model/aasist4_w2vbert_weighted.yaml) |

<p align="center">
  <img src="assets/data_overview.png" alt="Training data by group" width="80%"><br>
  <sub>Training hours by group (log scale): 20,848 h spoofed and 5,374 h bona fide speech from 42 sources in more than 40 languages.</sub>
</p>

## 🗂️ Repository layout

| Path | What it holds |
|:---|:---|
| [`release/aasist4/`](release/aasist4) | Self-contained inference package of the released model: `model.py`, CLI, ONNX export, throughput benchmark, 32-window scoring |
| [`configs/`](configs) | Hydra configs: data, training, validation, evaluation, augmentations and 40+ model definitions; [which config is which](configs/README.md) |
| [`models/`](models) | SSL encoders (W2V-BERT 2.0, XLS-R 300M–2B, WavLM, Whisper, OmniASR, USM, Qwen-Omni, X-Codec2, ReDimNet, ResNet), MLP/KAN bridges, AASIST, Conformer, ECAPA and Mamba back-ends |
| [`data/`](data) | Dataset registry (60+ corpora), CSV/Arrow loaders, codec simulation, RawBoost and waveform/spectrogram augmentation |
| [`train/`](train) | Accelerate + FSDP trainer with gradient checkpointing, `torch.compile`, resumable checkpoints and early stopping |
| [`evaluation/`](evaluation) | Per-dataset evaluation, multi-window evaluation, precision-aware and single-class scoring, external-model evaluation |
| [`scripts/`](scripts) | Experiment runners: cross-architecture transfer, augmentation, encoder scale, multi-window evaluation, plus SSL adaptation, XLS-R back-ends and seed repeats |
| [`deepfake_models_for_comparison/`](deepfake_models_for_comparison) | Wrappers and code of released baselines (AASIST3, Nes2Net, Res2TCNGuard, ResCapsGuard, XLSR-SLS, W2V2-AASIST, XLSR-TCM, AI4TRUST) |
| [`utils/`](utils) | Metrics (EER, minDCF, Cllr), checkpoint and FSDP precision helpers |
| [`tests/`](tests) | Unit tests and FSDP smoke tests |
| `*-experiments/` | Notes and result tables of each study run |
| [`release_26_04/`](release_26_04) | Earlier release: Spectra-AASIST and AASIST3 model cards and code |
| [`libs/`](libs) | Vendored dependencies (torch-audiomentations), with their own licenses |

## 🔧 Installation

```bash
git clone https://github.com/lab260ai/AASIST4.git
cd AASIST4
conda create -n aasist4 python=3.10 -y
conda activate aasist4
pip install uv
uv pip install -r requirements.txt
uv pip install omegaconf==2.3.0 hydra-core==1.3.2
```

A [`Dockerfile`](Dockerfile) with CUDA 12.1, PyTorch 2 and a static ffmpeg build is included. Codec augmentation
calls `ffmpeg`, so keep it on your `PATH`.

## 🏋️ Training

All paths and run settings come from a `.env` file. Copy the template and fill it in:

```bash
cp .env.example .env
# PROJECT_ROOT, CONFIG_PATH=configs, TRAIN_SCRIPT_PATH=train/train.py,
# ACCELERATE_CONFIG_PATH=configs/accelerate_config.yaml, DATASETS_ROOT, METADATA_ROOT, CHECKPOINTS_ROOT, ...
```

Each dataset is described by a metadata CSV (path, label, ...) under `METADATA_ROOT`; the corpora used for training,
validation and testing are listed in [`configs/data/data.yaml`](configs/data/data.yaml) and implemented in
[`data/datasets/`](data/datasets). [`convert_metadata_to_arrow.py`](convert_metadata_to_arrow.py) converts the CSVs to
Arrow for faster loading.

Train AASIST4 (Hydra overrides go after the script):

```bash
bash train/train.sh model=aasist4_w2vbert_weighted
```

Any other model in [`configs/model/`](configs/model) trains the same way, for example
`model=w2v2x300m_2mlp_mlp_aasist` (XLS-R 300M + AASIST). Multi-GPU settings live in
[`configs/accelerate_config.yaml`](configs/accelerate_config.yaml) (FSDP);
[`configs/accelerate_config_single_gpu.yaml`](configs/accelerate_config_single_gpu.yaml) runs on one GPU.
[`convert_fsdp_to_pt_and_safetensors.py`](convert_fsdp_to_pt_and_safetensors.py) turns an FSDP checkpoint into a single
`.pt`/`.safetensors` file.

## 📏 Evaluation

Score a checkpoint on every test set in [`configs/evaluation/data/data.yaml`](configs/evaluation/data/data.yaml):

```bash
MODEL_PATH=/path/to/checkpoint.pt bash evaluation/eval.sh
```

Scores and per-dataset EERs go to `<run_dir>/evaluation/<checkpoint_name>/`. Multi-window evaluation, as in the
report, is run by [`scripts/run_multisegment_evaluation.py`](scripts/run_multisegment_evaluation.py), and released
baselines by [`scripts/run_external_native_evaluation.py`](scripts/run_external_native_evaluation.py).

To compare against 76 systems on 34 datasets with the same protocol, submit scores to the
[Speech Anti-Spoofing Arena](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena)
with the [`speech_spoof_bench`](https://github.com/lab260ai/speech_spoof_bench) toolkit.

## 🔬 Reproducing the studies

| Study in the report | Model config | Runner | Notes and results |
|:---|:---|:---|:---|
| Learning rate | `w2v2x300_2mlp_kan_aasist` | `train/train.sh` with `train.lr=<lr>` | |
| Classifier type | `w2v2x300m_2mlp_mlp_aasist`, `w2v2x300_2mlp_kan_aasist`, `w2v2x300_2mlp_mlp_plus_aasist`, `w2v2x300m_2mlp_conformer`, `w2v2x300m_2mlp_ecapa` | `train/train.sh` | |
| Encoder blocks, graph width and depth | `w2v2_base_weighted_2mlp_mlp_aasist`, `w2v2_base_weighted_mlp_mhsa_aasist`, `w2v2_base_weighted_mlp_trainable_fusion` | `train/train.sh` | see the note in [`configs/README.md`](configs/README.md) |
| Layer aggregation | `w2v2x300m_2mlp_mlp_aasist`, `w2v2_base_weighted_2mlp_mlp_aasist`, `w2v2_base_gated_mlp_aasist`, `w2v_bert2_2mlp_mlp_plus_aasist`, `w2v_bert2_weighted_2mlp_mlp_plus_aasist` | `train/train.sh` | |
| Front-end family | `baseline_v3`, `w2v2_omni_300m`, `w2v_bert2_*`, `usm_2mlp_mlp_plus_aasist`, `qwen3_omni_2mlp_mlp_plus_aasist`, `redimnet_b6_*`, `resnet100_*` | `train/train.sh` | |
| Front-end scale | `w2v2x1b_2mlp_mlp_aasist`, `w2v2x2b_2mlp_mlp_aasist`, `w2v2_omni_1b_weighted`, `w2v2_omni_3b_weighted` | [`scripts/run_xlsr1b_training.py`](scripts/run_xlsr1b_training.py), [`scripts/start_xlsr2b_training.sh`](scripts/start_xlsr2b_training.sh) | [`model-experiments/`](model-experiments) |
| Amount of training data | `w2v2x300m_2mlp_mlp_aasist` + `train_data_percent` | `train/train.sh` | |
| Cross-architecture transfer (36 runs) | `w2v2x300m_2mlp_mlp_aasist` | [`scripts/run_architecture_experiments.py`](scripts/run_architecture_experiments.py), [`scripts/run_architecture_evaluation.py`](scripts/run_architecture_evaluation.py) | [`tts-architecture-experiments/`](tts-architecture-experiments), [`scripts/ARCHITECTURE_EXPERIMENTS.md`](scripts/ARCHITECTURE_EXPERIMENTS.md) |
| Augmentations | `w2v2x300m_2mlp_mlp_aasist` + [`configs/augmentations/experiments/`](configs/augmentations/experiments) | [`scripts/run_augmentation_experiments.py`](scripts/run_augmentation_experiments.py), [`scripts/run_augmentation_combinations.py`](scripts/run_augmentation_combinations.py) | [`augmentation-experiments/`](augmentation-experiments) |
| Multi-segment averaging | `aasist4_w2vbert_weighted`, `w2v2_omni_1b_weighted`, `w2v2_omni_3b_weighted` | [`scripts/run_multisegment_evaluation.py`](scripts/run_multisegment_evaluation.py) | [`multi-segment-evaluation/`](multi-segment-evaluation) |

The full config-by-config mapping, how to read the config names and which configs the report did not use are in
**[`configs/README.md`](configs/README.md)**. Not in the report: SSL adaptation with LoRA
([`scripts/run_ssl_adaptation.py`](scripts/run_ssl_adaptation.py), [`finetuning-experiments/`](finetuning-experiments)),
XLS-R with Nes2Net and Mamba back-ends ([`scripts/run_xlsr_backend_experiments.py`](scripts/run_xlsr_backend_experiments.py))
and seed repeats ([`scripts/run_aasist_seed_repeats.py`](scripts/run_aasist_seed_repeats.py)).

Each runner has a `scripts/start_*.sh` launcher. Some notes in the `*-experiments/` folders are in Russian.

## 📦 Released models and datasets

| Resource | Link |
|:---|:---|
| 🤗 AASIST4 weights, ONNX, evaluation scores | [lab260/AASIST4](https://huggingface.co/lab260/AASIST4) |
| 🤗 Collection | [Model, datasets and Arena](https://huggingface.co/collections/bitmanagerai-speech-lab/aasist4) |
| 🏆 Leaderboard | [Speech Anti-Spoofing Arena](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena) |
| 🧪 Evaluation toolkit | [lab260ai/speech_spoof_bench](https://github.com/lab260ai/speech_spoof_bench) |
| 🌐 Project page | [bitmanagerai-speech-lab.github.io/aasist4_release](https://bitmanagerai-speech-lab.github.io/aasist4_release/) |
| 📄 Technical report | [arXiv:2612.23279](https://arxiv.org/abs/2612.23279) |
| 🗣️ LRLspoof, 66 languages | [lab260/LRLspoof](https://huggingface.co/datasets/lab260/LRLspoof) · [arXiv:2603.02364](https://arxiv.org/abs/2603.02364) |
| 🇷🇺 RuASD and RuASD-Hard | [lab260/RuASD](https://huggingface.co/datasets/lab260/RuASD) · [arXiv:2604.02374](https://arxiv.org/abs/2604.02374) |
| 🩺 EchoOfDysarthria | [lab260/EchoOfDysarthria](https://huggingface.co/datasets/lab260/EchoOfDysarthria) |

## 📝 Citation

```bibtex
@misc{borodin2026aasist4largescalestudyspeech,
      title={AASIST4: A Large-Scale Study of Speech Deepfake Detection across Foundation Models, Data and Benchmarks}, 
      author={Kirill Borodin and Maxim Maslov and Vasilii Kudryavtsev and German Berezin and Ksenia Lysikova and Nikita Vasiliev and Ivan Viakhirev and Grach Mkrtchian},
      year={2026},
      eprint={2612.23279},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2612.23279}, 
}
```

## ⚖️ License

The original code and materials in this repository are released under
[CC BY-NC 4.0](LICENSE.md). Third-party code in [`deepfake_models_for_comparison/`](deepfake_models_for_comparison)
and [`libs/`](libs) keeps its original license. The model weights are covered by the license on their
[Hugging Face page](https://huggingface.co/lab260/AASIST4).

Copyright © 2026 BitmanagerAI and lab260.

## 🙏 Acknowledgements

AASIST4 builds on [AASIST](https://github.com/clovaai/aasist) and
[W2V-BERT 2.0](https://huggingface.co/facebook/w2v-bert-2.0). We thank the authors of the datasets and released
detectors used in this study.

<p align="center"><sub><b>BitmanagerAI</b> · <b>lab260</b></sub></p>
