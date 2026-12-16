# SSL adaptation: XLS-R 300M and W2V-BERT 2.0

Started 7 November 2026. This round changes which SSL parameters are trained; it is not an augmentation ablation. It uses the entire default data configuration: 52 train sources, 9 validation sources and all 26 test/reference CSVs. Single-CSV overrides are cleared, train percent is 100%, per-dataset codec/augmentation flags and `configs/augmentations/augmentations.yaml` are preserved. Audio loading/preparation stays in the original train/evaluation pipeline.

The repeated LoRA wording is treated as one policy: LoRA inside SSL and a fully trainable MLP/AASIST head. There are five policies for each of two encoders, ten runs total. The implementation also supports a frozen head via `train_head: false`, but that extra variant is not queued.

| Order | Encoder | SSL policy | Trainable encoder blocks (0-based) | MLP/AASIST |
|---:|---|---|---|---|
| 01 | XLS-R 300M | LoRA | q/v adapters in all 24 blocks | full train |
| 02 | XLS-R 300M | last half | 12–23 | full train |
| 03 | XLS-R 300M | first half | 0–11 | full train |
| 04 | XLS-R 300M | last layer | 23 | full train |
| 05 | XLS-R 300M | frozen SSL | none | full train |
| 06 | W2V-BERT 600M | LoRA | q/v adapters in all 24 blocks | full train |
| 07 | W2V-BERT 600M | last half | 12–23 | full train |
| 08 | W2V-BERT 600M | first half | 0–11 | full train |
| 09 | W2V-BERT 600M | last layer | 23 | full train |
| 10 | W2V-BERT 600M | frozen SSL | none | full train |

Models: `facebook/wav2vec2-xls-r-300m` and `facebook/w2v-bert-2.0`, final hidden state, the existing common 1024→128 MLP and AASIST head. The weighted-layer W2V-BERT configuration is not used. First/last refer to signal flow from input toward the head. Frontend, feature projection and any positional/normalization parameters outside the selected encoder blocks remain frozen for partial-block modes.

LoRA is implemented in `models/ssl_training.py` as `W x + (alpha/r) B A x`, rank 16, alpha 32, dropout 0.05, Kaiming A and zero B. It replaces only query/value Linear projections (`q_proj/v_proj` or `linear_q/linear_v`). The pretrained base weights and all non-adapter SSL parameters stay frozen. This is a native PyTorch implementation of [LoRA](https://arxiv.org/abs/2106.09685), without an additional PEFT dependency. Full checkpoints retain both base and adapter weights and can be reconstructed from the saved model config for evaluation.

Frozen modules stay in eval mode so frozen W2V-BERT BatchNorm statistics do not change. Selected encoder blocks stay in train mode; for LoRA only adapter dropout is active inside SSL. The head remains in train mode. These policies also preserve gradient propagation through the frozen later blocks when training the first half. The policy is reapplied on every `model.train()`. Legacy model configurations without `ssl_training` retain their previous behavior, including the train entrypoint's old unfreeze-all default.

Training uses Conda `antispoof3`, 6 GPU FSDP/BF16 with `use_orig_params: true`, batch 32 per GPU, accumulation 1, lr=1e-5, maximum 10 epochs, validation every 25000 train batches, early stop after 50000 without pooled validation EER improvement. Only the best checkpoint is retained per run. Every experiment starts from its pretrained model, not a checkpoint from the previous experiment. XLS-R runs first because its cache is available; W2V-BERT prefetches into a separate project cache. Revisions and code fingerprints are recorded. The same hyperparameters are used across policies; LoRA's learning rate is not independently tuned.

Launch: `bash scripts/start_ssl_adaptation.sh`. Tmux starts in Conda base; session `ssl-adaptation` activates antispoof3 and invokes the existing `train/train.sh`. The queue updates `.env` WANDB_RUN_NAME/MLOP_RUN before each job and uses a separate private environment per run. Originals and previous series are preserved. Current status, logs and completion markers: `runs/sequence_20261107/`. Training outputs: `outputs/ssl_adaptation_<encoder>_<position>_<mode>/run_*/`. Every run saves `trainability.json` with actual trainable counts, names and selected layers. Trackers are TensorBoard as in the current project setup.

After all ten training runs, `scripts/run_ssl_adaptation_evaluation.py` automatically evaluates all best checkpoints through the original `evaluation/eval.sh` and `evaluation/single_class_evaluation.py`. All 26 default CSVs are scored, including all four one-class datasets; undefined metrics are null/N/A while per-audio logits are saved. Audio preparation is the original mono/16 kHz/preemphasis/random crop-pad 64600 protocol, with TTA/window slicing disabled. Score count, path order, labels and finite values are checked before accepting each CSV. Results will appear in `test_evaluation_20261107/`, including status.json, results.md, metrics.csv, eer_matrix.csv and `01..10/scores/<subset>.csv`.

The runner stops on a failed training/evaluation process, and skips training jobs with matching completion definitions when restarted. An incomplete training job restarts from pretrained weights; it is not an implicit checkpoint resume.

Verification: `tests/test_ssl_training.py` tests LoRA initialization/math, actual optimization of both real reduced HuggingFace encoders for all five modes, frozen parameters/buffers and state round-trip. `tests/smoke_ssl_training_fsdp.py` runs two real optimizer steps for all ten encoder/policy combinations on two GPUs with FSDP/BF16. Preflight results and composed-config checks are in `runs/sequence_20261107/preflight_verification.json`.
