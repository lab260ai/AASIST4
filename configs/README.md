# Configs

This project uses [Hydra](https://hydra.cc). Pick a model with `model=<file name>` (without `.yaml`), e.g.
`bash train/train.sh model=aasist4_w2vbert_weighted`. This page maps every model config in [`model/`](model) to the
experiment of the technical report ([arXiv:2612.23279](https://arxiv.org/abs/2612.23279)) that used it.

## Reading a model config

Each file in `model/` has three parts: `ssl_encoder` (front-end), `bridge` and `aasist` (back-end).

| Part of the name or field | Meaning |
|:---|:---|
| `w2v2x300m`, `w2v2x1b`, `w2v2x2b` | XLS-R 300M / 1B / 2B front-end |
| `w2v_bert2` | W2V-BERT 2.0 front-end |
| `weighted` / `base_weighted` | softmax-weighted sum of all hidden layers; otherwise the last layer only |
| `gated` | utterance-dependent layer weights (router) |
| `2mlp` | two-layer MLP bridge, 1024 → 128 → 128 |
| `aasist: kanaasist` | the AASIST back-end class. Despite the name, it is AASIST, AASIST3 or AASIST+ depending on `layer_type` |
| `layer_type: Linear` | plain linear projections: **AASIST / AASIST4** |
| `layer_type: KANLinear` | KAN layers: **AASIST3** |
| `layer_type: LinearPlus11.97` | each projection is a two-layer MLP, sized to match AASIST3: **AASIST+** |
| `_mlp_plus_` in a file name | no meaning; only `layer_type` decides AASIST+ |

> [!IMPORTANT]
> **The back-end structure is set in code, not in the config.** `models/kan_aasist/model.py` builds the AASIST4
> back-end: ConvNeXt encoder and 8 branches of 3 HS-GAL layers. Before 2026-01-29 the same class built a residual
> (later Res2Net) encoder with 4 branches of 2 layers. The classifier-type, encoder-block and graph width/depth studies
> were trained with those earlier versions, under the same config names. Loading one of those configs with this code
> gives the AASIST4 back-end, not the variant in the report.

## Configs used in the report

| Report section | Row | Config |
|:---|:---|:---|
| **Learning rate** | AASIST3, lr 3e-4 / 3e-5 / **1e-5** | [`w2v2x300_2mlp_kan_aasist`](model/w2v2x300_2mlp_kan_aasist.yaml), learning rate set in `train/train.yaml` |
| **Classifier type** | AASIST | [`w2v2x300m_2mlp_mlp_aasist`](model/w2v2x300m_2mlp_mlp_aasist.yaml), trained with the earlier 4×2 residual back-end |
| | AASIST3 (KAN) | [`w2v2x300_2mlp_kan_aasist`](model/w2v2x300_2mlp_kan_aasist.yaml) |
| | AASIST+ | [`w2v2x300_2mlp_mlp_plus_aasist`](model/w2v2x300_2mlp_mlp_plus_aasist.yaml) |
| | Conformer | [`w2v2x300m_2mlp_conformer`](model/w2v2x300m_2mlp_conformer.yaml) |
| | ECAPA-TDNN | [`w2v2x300m_2mlp_ecapa`](model/w2v2x300m_2mlp_ecapa.yaml) |
| **Encoder blocks** | residual / Res2Net / ConvNeXt | [`w2v2_base_weighted_2mlp_mlp_aasist`](model/w2v2_base_weighted_2mlp_mlp_aasist.yaml); the block is chosen in code |
| **Graph width and depth** | baseline 4×2, deeper 4×3 / 4×4, 8×3 (AASIST4), 16×3 | [`w2v2_base_weighted_2mlp_mlp_aasist`](model/w2v2_base_weighted_2mlp_mlp_aasist.yaml) with different code versions |
| | + MHSA | [`w2v2_base_weighted_mlp_mhsa_aasist`](model/w2v2_base_weighted_mlp_mhsa_aasist.yaml) |
| | + Learnable fusion | [`w2v2_base_weighted_mlp_trainable_fusion`](model/w2v2_base_weighted_mlp_trainable_fusion.yaml) |
| **Layer aggregation** | XLS-R last layer | [`w2v2x300m_2mlp_mlp_aasist`](model/w2v2x300m_2mlp_mlp_aasist.yaml) |
| | XLS-R weighted | [`w2v2_base_weighted_2mlp_mlp_aasist`](model/w2v2_base_weighted_2mlp_mlp_aasist.yaml) |
| | XLS-R gated | [`w2v2_base_gated_mlp_aasist`](model/w2v2_base_gated_mlp_aasist.yaml) |
| | W2V-BERT last layer | [`w2v_bert2_2mlp_mlp_plus_aasist`](model/w2v_bert2_2mlp_mlp_plus_aasist.yaml) |
| | W2V-BERT weighted (AASIST4) | [`w2v_bert2_weighted_2mlp_mlp_plus_aasist`](model/w2v_bert2_weighted_2mlp_mlp_plus_aasist.yaml) |
| **Front-end family** | XLS-R 300M (weighted) | [`baseline_v3`](model/baseline_v3.yaml), same content as `w2v2_base_weighted_2mlp_mlp_aasist`, trained with the 8×3 back-end |
| | OmniASR 300M | [`w2v2_omni_300m`](model/w2v2_omni_300m.yaml) |
| | W2V-BERT 2.0 | [`w2v_bert2_2mlp_mlp_plus_aasist`](model/w2v_bert2_2mlp_mlp_plus_aasist.yaml) |
| | W2V-BERT 2.0 weighted (**AASIST4**) | [`aasist4_w2vbert_weighted`](model/aasist4_w2vbert_weighted.yaml) = [`w2v_bert2_weighted_2mlp_mlp_plus_aasist`](model/w2v_bert2_weighted_2mlp_mlp_plus_aasist.yaml) |
| | USM (Gemma 3n) | [`usm_2mlp_mlp_plus_aasist`](model/usm_2mlp_mlp_plus_aasist.yaml) |
| | Qwen3-Omni AuT | [`qwen3_omni_2mlp_mlp_plus_aasist`](model/qwen3_omni_2mlp_mlp_plus_aasist.yaml) |
| | ReDimNet-B6 | [`redimnet_b6_2mlp_mlp_plus_aasist`](model/redimnet_b6_2mlp_mlp_plus_aasist.yaml) (AASIST+ projections, see below) |
| | SimAM-ResNet-100 | [`resnet100_2mlp_mlp_plus_aasist`](model/resnet100_2mlp_mlp_plus_aasist.yaml) (AASIST+ projections, see below) |
| **Front-end scale** | XLS-R 1B / 2B (last layer) | [`w2v2x1b_2mlp_mlp_aasist`](model/w2v2x1b_2mlp_mlp_aasist.yaml) / [`w2v2x2b_2mlp_mlp_aasist`](model/w2v2x2b_2mlp_mlp_aasist.yaml) |
| | OmniASR 1B / 3B (weighted) | [`w2v2_omni_1b_weighted`](model/w2v2_omni_1b_weighted.yaml) / [`w2v2_omni_3b_weighted`](model/w2v2_omni_3b_weighted.yaml) |
| **Amount of training data** | 1, 5, 10, 25, 50% | [`w2v2x300m_2mlp_mlp_aasist`](model/w2v2x300m_2mlp_mlp_aasist.yaml) with `train_data_percent=<N>` |
| **Same architecture, other data** | our three models | the AASIST, AASIST3 and weighted XLS-R runs above; no extra config |
| **Cross-architecture transfer** | 36 runs | [`w2v2x300m_2mlp_mlp_aasist`](model/w2v2x300m_2mlp_mlp_aasist.yaml) |
| **Augmentations** | with / without (weighted XLS-R, 4×2) | [`w2v2_base_weighted_2mlp_mlp_aasist`](model/w2v2_base_weighted_2mlp_mlp_aasist.yaml) |
| | one group at a time, 12 profiles | [`w2v2x300m_2mlp_mlp_aasist`](model/w2v2x300m_2mlp_mlp_aasist.yaml) + a profile from [`augmentations/experiments/`](augmentations/experiments) |
| | SpecAugment | [`w2v2x300m_2mlp_mlp_aasist_specaugment`](model/w2v2x300m_2mlp_mlp_aasist_specaugment.yaml) |
| **Multi-segment averaging** | W2V-BERT, OmniASR 1B, OmniASR 3B | [`aasist4_w2vbert_weighted`](model/aasist4_w2vbert_weighted.yaml), [`w2v2_omni_1b_weighted`](model/w2v2_omni_1b_weighted.yaml), [`w2v2_omni_3b_weighted`](model/w2v2_omni_3b_weighted.yaml) |

**ReDimNet-B6 and SimAM-ResNet-100.** These two configs use `layer_type: LinearPlus11.97`, so their back-end has the
AASIST+ projections, not the plain linear ones of AASIST4. The saved config of the SimAM-ResNet run confirms it.

### Augmentation profiles

The files in [`augmentations/experiments/`](augmentations/experiments) are the profiles of the augmentation study.
C: codec simulation; W: waveform augmentation; R: RawBoost; S: SpecAugment (feature masking).

| Profile | C | W | R | S |
|:---|:-:|:-:|:-:|:-:|
| `no_augmentations` | | | | |
| `codec_only` | ✓ | | | |
| `waveform_only` | | ✓ | | |
| `rawboost_only` | | | ✓ | |
| `spectrogram_only` | | | | ✓ |
| `codec_waveform` | ✓ | ✓ | | |
| `codec_rawboost` | ✓ | | ✓ | |
| `codec_specaugment` | ✓ | | | ✓ |
| `all_without_codec` | | ✓ | ✓ | ✓ |
| `all_without_rawboost` | ✓ | ✓ | | ✓ |
| `all_without_specaugment` | ✓ | ✓ | ✓ | |
| `all_without_waveform` | ✓ | | ✓ | ✓ |

## Configs not used in the report

| Config | Status |
|:---|:---|
| `whisper_large_v3_2mlp_mlp_plus_aasist`, `whisper_large_v3_weighted_2mlp_mlp_plus_aasist`, `xcodec2_2mlp_mlp_plus_aasist`, `usm_weighted_2mlp_mlp_plus_aasist`, `qwen3_omni_weighted_2mlp_mlp_plus_aasist`, `w2v2_omni_300m_weighted` | other front-ends, not reported |
| `xlsr300m_nes2net`, `xlsr300m_mamba` | XLS-R 300M with Nes2Net and Mamba back-ends, not reported |
| `xlsr300m_ssl_adaptation`, `w2v_bert2_ssl_adaptation` | LoRA adaptation of the front-end, not reported |
| `aasist1_xlsr300m` | classic SSL-AASIST (linear 1024 → 128), used for seed repeats, not reported |
| `wavlm_large_2mlp_kan_aasist`, `w2v2_large_2mlp_kan_aasist`, `w2v2_large_mlp_kan_aasist`, `w2v2x2b_mlp_kan_aasist` | earlier AASIST3-era experiments |
| `w2v2x300_mlp_kan_aasist` | **does not load**: back-end `simple_aasist` is no longer in the code |
| `wavlm_base_mlp_kan_aasist`, `wavlm_base_weighted_mlp_kan_aasist` | **do not load**: bridge `nonlinear` is no longer in the code |

## Hydra structure and paths

This project uses Hydra for configuration management. The configuration files are located in the `configs` directory.

### Structure

- `configs.yaml`: Main configuration file that includes all other configurations
- `paths.yaml`: Base paths configuration
- `data/data.yaml`: Dataset configuration
- `model/`: Model configurations
- `loss/`: Loss function configurations
- `train/`: Training configurations
- `val/`: Validation configurations
- `augmentations/`: Augmentation configurations

### Path Configuration

The `paths.yaml` file defines all paths that are used throughout the project. This allows you to define paths in a single place and reuse them in other configuration files.

#### Path Structure

The path configuration is structured hierarchically:

```yaml
# Base paths
datasets_root: /path/to/datasets
metadata_root: /path/to/metadatas

# Dataset-specific paths
datasets:
  asvspoof:
    base: ${datasets_root}/asvspoof
    2019:
      la:
        train:
          root: ${datasets.asvspoof.base}/asvspoof2019/LA/ASVspoof2019_LA_train/flac
          meta: ${datasets.asvspoof.base}/asvspoof2019/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt
```

This hierarchical structure makes it easy to organize and reference paths throughout the configuration.

#### Environment Variables

You can override the base paths using environment variables:

- `DATASETS_ROOT`: Root directory for all datasets
- `METADATA_ROOT`: Root directory for metadata files
- `CHECKPOINTS_ROOT`: Root directory for model checkpoints
- `LOGS_ROOT`: Root directory for logs

#### Using Path Variables

In other configuration files, you can use the path variables like this:

```yaml
root_dir: ${paths.datasets.asvspoof.5.train.root}
meta_path: ${paths.datasets.asvspoof.5.train.meta}
annot: ${paths.metadata_root}/asvspoof5_train.csv
```

### Running with Custom Paths

You can run the training script with custom paths:

```bash
# Set environment variables
export DATASETS_ROOT=/path/to/your/datasets
export METADATA_ROOT=/path/to/your/metadatas

# Run the training script
python train.py
```

Or override them directly in the command line:

```bash
python train.py paths.datasets_root=/path/to/your/datasets
```
