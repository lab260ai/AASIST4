# Architecture experiments: test results

All 36 experiments finished evaluation on the architecture test CSVs. Values below are **EER (%)**; lower is better. Each run uses its best checkpoint selected on validation data. The test results are descriptive and were not used to choose those checkpoints.

## Main findings

- Lowest equal-weight mean across the 21 two-class subsets: **experiment 18** (exp1_leave_one_out_global_18_holdout_codec), **5.24%**. The next three are 17 (6.56%), 16 (7.83%), 15 (9.16%).
- Lowest mean across the four full sets (Codec, TTS, vocoder, voice conversion): **experiment 15**, **6.02%**. Its full-set EERs are C-Full 2.75%, T-Full 15.08%, V-Full 4.74%, VC-Full 1.49%.
- The leave-one-out runs average **17.06%** across their per-run subset means; the one-to-rest runs average **31.46%**. Their training coverage differs, so this is a comparison of the observed runs, not a controlled estimate of method superiority.
- Domain focus is visible in the global one-to-rest runs: experiment 33 scores 3.21% on T-Full, 34 scores 6.67% on V-Full, 35 scores 3.15% on VC-Full, and 36 scores 1.50% on C-Full. Their other full-set scores are often much higher; see the complete table.
- **T-GAN has no EER.** Its prepared CSV contains 9,302 bona fide samples and no spoof samples. `N/A` marks this undefined metric for all runs.

## Complete EER table

Columns are the test subsets listed in the key below. **Bold** marks the lowest observed EER in each subset. `Mean¹` is an unweighted mean of the 21 defined subset EERs for that experiment.

| Experiment | C-Full | T-LLM | T-RNN | T-GAN | T-NAR | T-Diff | T-Flow | T-Norm | T-Full | T-Multi | T-Single | T-Zero | V-Classic | V-AR | V-GAN | V-Diff | V-Flow | V-Full | VC-GAN | VC-Diff | VC-Other | VC-Full | Mean¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 · LOO/tts 01 holdout AR RNN | 33.96 | 3.58 | 5.38 | N/A | 0.90 | **3.25** | 0.74 | 1.47 | **2.96** | 1.49 | 2.41 | **3.70** | 40.96 | 35.58 | 40.08 | 25.67 | 36.47 | 37.92 | 20.40 | 10.09 | 12.64 | 12.49 | 15.82 |
| 02 · LOO/tts 02 holdout AR LLM | 42.03 | 14.91 | 1.37 | N/A | 1.04 | 3.67 | 1.28 | 2.16 | 7.59 | 20.77 | 6.42 | 10.64 | 31.74 | 40.07 | 44.13 | 27.03 | 43.34 | 41.18 | 22.03 | 31.81 | 13.75 | 17.13 | 20.19 |
| 03 · LOO/tts 03 holdout NAR transformer | 35.04 | 4.06 | 1.21 | N/A | 5.03 | 3.63 | 0.65 | 2.96 | 3.71 | 3.33 | 8.18 | 4.14 | 35.47 | 29.29 | 37.72 | 23.95 | 34.93 | 35.28 | 19.80 | 25.78 | 22.57 | 22.26 | 17.09 |
| 04 · LOO/tts 04 holdout diffusion | 29.59 | 2.61 | 0.60 | N/A | 0.35 | 8.34 | 0.31 | **0.78** | 4.81 | **1.09** | 1.91 | 5.31 | 28.63 | 28.55 | 35.57 | 20.35 | 26.88 | 32.46 | 13.91 | 18.40 | 9.66 | 11.54 | 13.41 |
| 05 · LOO/tts 05 holdout flow matching | 25.92 | 6.48 | 2.98 | N/A | 2.11 | 5.21 | 3.87 | 4.69 | 5.14 | 7.68 | 12.17 | 5.55 | 35.70 | 31.88 | 36.16 | 22.68 | 31.62 | 33.94 | 14.18 | 19.40 | 29.50 | 27.48 | 17.35 |
| 06 · LOO/tts 06 holdout normalizing flow | 31.43 | 4.39 | 2.38 | N/A | 1.42 | 4.55 | 0.79 | 10.29 | 5.84 | 8.62 | 21.41 | 4.13 | 32.53 | 30.75 | 38.89 | 25.75 | 35.68 | 36.74 | 18.38 | 17.70 | 25.04 | 23.80 | 18.12 |
| 07 · LOO/vocoder 07 holdout classical | 23.08 | 33.79 | 17.28 | N/A | 17.12 | 18.18 | 15.06 | 36.70 | 27.01 | 5.48 | 56.45 | 24.39 | 33.31 | 1.39 | **3.99** | 0.84 | 1.25 | 6.41 | 12.25 | 18.96 | 21.04 | 20.27 | 18.77 |
| 08 · LOO/vocoder 08 holdout neural AR | 24.97 | 34.03 | 18.60 | N/A | 18.59 | 22.59 | 17.10 | 36.84 | 28.94 | 8.74 | 49.54 | 26.79 | 3.00 | 14.50 | 4.52 | 1.22 | 1.70 | 5.12 | 12.17 | 22.64 | 24.98 | 24.51 | 19.10 |
| 09 · LOO/vocoder 09 holdout neural GAN | 42.05 | 38.55 | 17.51 | N/A | 21.82 | 33.78 | 36.03 | 33.65 | 33.98 | 20.08 | 33.50 | 35.84 | **1.05** | **0.51** | 37.78 | **0.20** | 0.72 | 31.20 | 20.46 | 44.49 | 33.56 | 35.79 | 26.31 |
| 10 · LOO/vocoder 10 holdout neural diffusion | 22.88 | 32.65 | 18.56 | N/A | 19.39 | 24.36 | 16.71 | 38.16 | 29.13 | 14.14 | 55.90 | 26.49 | 4.93 | 3.44 | 8.46 | 7.06 | 4.34 | 7.41 | 10.37 | 26.34 | 31.53 | 29.66 | 20.57 |
| 11 · LOO/vocoder 11 holdout neural flow | 24.93 | 35.56 | 18.66 | N/A | 15.00 | 21.72 | 16.85 | 34.61 | 28.28 | 7.08 | 49.74 | 25.45 | 2.31 | 1.67 | 4.47 | 0.88 | 4.26 | **3.95** | 13.34 | 19.40 | 22.70 | 21.62 | 17.74 |
| 12 · LOO/vc 12 holdout GAN | 35.40 | 19.20 | 18.74 | N/A | 8.18 | 21.31 | 27.96 | 15.75 | 18.82 | 37.66 | 17.41 | 15.94 | 34.20 | 31.72 | 40.00 | 33.92 | 48.44 | 38.51 | 31.34 | 0.13 | **0.44** | 5.42 | 23.83 |
| 13 · LOO/vc 13 holdout diffusion | 34.10 | 17.71 | 11.76 | N/A | 6.13 | 15.97 | 22.52 | 12.25 | 14.78 | 20.87 | 13.12 | 13.29 | 32.11 | 32.16 | 40.29 | 24.03 | 47.63 | 37.58 | **0.70** | 22.78 | 0.52 | 8.94 | 20.44 |
| 14 · LOO/vc 14 holdout other | 34.04 | 25.91 | 23.91 | N/A | 23.62 | 32.39 | 33.55 | 32.96 | 31.41 | 22.13 | 43.31 | 29.67 | 23.52 | 35.28 | 43.07 | 27.54 | 38.01 | 39.10 | **0.70** | 0.31 | 41.23 | 37.88 | 29.50 |
| 15 · LOO/global 15 holdout tts | 2.75 | 17.27 | 8.70 | N/A | 6.53 | 14.05 | 13.74 | 15.82 | 15.08 | 7.25 | 41.03 | 15.09 | 7.44 | 4.05 | 4.86 | 0.99 | 4.56 | 4.74 | 4.94 | 0.79 | 1.20 | 1.49 | 9.16 |
| 16 · LOO/global 16 holdout vocoder | 2.42 | 5.33 | 3.44 | N/A | 1.66 | 3.72 | 1.83 | 4.20 | 4.28 | 1.57 | 9.34 | 4.73 | 21.66 | 14.76 | 31.56 | 10.04 | 9.40 | 27.13 | 4.04 | 0.63 | 1.26 | **1.43** | 7.83 |
| 17 · LOO/global 17 holdout vc | 5.48 | 4.86 | 4.07 | N/A | 1.74 | 3.84 | 2.61 | 4.33 | 4.34 | 1.69 | 8.70 | 4.56 | 9.32 | 6.21 | 12.24 | 1.63 | 5.09 | 10.78 | 8.11 | 16.71 | 10.59 | 10.78 | 6.56 |
| 18 · LOO/global 18 holdout codec | 17.82 | 3.90 | 4.13 | N/A | 1.33 | 4.36 | 3.28 | 3.78 | 3.88 | 2.68 | 7.05 | 3.89 | 9.61 | 7.98 | 8.71 | 2.24 | 7.70 | 8.23 | 5.55 | 1.20 | 1.16 | 1.56 | 5.24 |
| 19 · OTO/tts 19 train AR RNN | 38.30 | 27.71 | **0.49** | N/A | 3.76 | 24.22 | 24.35 | 14.14 | 22.09 | 25.57 | 27.61 | 26.26 | 48.36 | 44.98 | 43.81 | 29.77 | 32.06 | 43.03 | 21.13 | 53.82 | 26.75 | 29.66 | 28.95 |
| 20 · OTO/tts 20 train AR LLM | 33.64 | **2.00** | 18.56 | N/A | 13.56 | 19.09 | 8.05 | 19.30 | 15.24 | 1.24 | 17.43 | 5.22 | 30.26 | 32.54 | 44.24 | 33.84 | 48.03 | 41.34 | 26.26 | 22.33 | 16.31 | 17.17 | 22.17 |
| 21 · OTO/tts 21 train NAR transformer | 50.71 | 31.38 | 14.41 | N/A | **0.17** | 27.86 | 21.07 | 21.08 | 25.52 | 36.33 | 20.66 | 28.99 | 41.87 | 47.56 | 50.97 | 48.02 | 41.56 | 48.68 | 36.30 | 48.80 | 29.58 | 31.20 | 33.46 |
| 22 · OTO/tts 22 train diffusion | 38.54 | 19.52 | 17.03 | N/A | 10.80 | 8.11 | 13.96 | 20.86 | 16.49 | 22.36 | 40.40 | 15.86 | 52.25 | 48.32 | 40.98 | 37.14 | 42.84 | 41.66 | 28.52 | 43.13 | 28.95 | 30.24 | 29.43 |
| 23 · OTO/tts 23 train flow matching | 55.22 | 21.11 | 20.80 | N/A | 15.21 | 22.91 | **0.22** | 26.70 | 23.41 | 22.96 | 13.85 | 19.92 | 51.68 | 44.79 | 48.02 | 33.63 | 40.51 | 46.32 | 31.81 | 39.86 | 23.87 | 26.75 | 29.98 |
| 24 · OTO/tts 24 train normalizing flow | 42.83 | 22.80 | 7.85 | N/A | 11.68 | 16.08 | 6.18 | 0.92 | 14.88 | 32.16 | **1.06** | 20.19 | 53.17 | 49.98 | 44.89 | 51.96 | 32.51 | 45.48 | 33.29 | 30.19 | 19.90 | 22.21 | 26.68 |
| 25 · OTO/vocoder 25 train classical | 44.82 | 50.07 | 50.31 | N/A | 44.36 | 50.00 | 49.50 | 41.76 | 50.14 | 55.35 | 34.42 | 49.96 | 1.90 | 57.41 | 50.93 | 44.57 | 49.65 | 50.15 | 40.37 | 60.96 | 44.24 | 44.57 | 45.97 |
| 26 · OTO/vocoder 26 train neural AR | 38.30 | 39.08 | 18.30 | N/A | 15.60 | 38.67 | 42.90 | 35.30 | 37.68 | 38.58 | 50.06 | 38.80 | 20.24 | 0.56 | 38.33 | 13.30 | 19.48 | 35.09 | 26.94 | 49.86 | 29.77 | 30.91 | 31.32 |
| 27 · OTO/vocoder 27 train neural GAN | 19.35 | 34.89 | 24.17 | N/A | 23.35 | 24.12 | 16.89 | 40.54 | 30.79 | 16.60 | 62.94 | 29.23 | 37.94 | 14.16 | 6.51 | 12.59 | 8.77 | 10.68 | 17.27 | 22.87 | 38.93 | 36.18 | 25.18 |
| 28 · OTO/vocoder 28 train neural diffusion | 42.88 | 41.41 | 28.41 | N/A | 26.45 | 37.96 | 38.28 | 34.94 | 35.85 | 24.76 | 45.34 | 41.92 | 45.41 | 36.29 | 43.22 | 1.06 | 30.06 | 41.26 | 29.68 | 59.57 | 37.02 | 38.82 | 36.22 |
| 29 · OTO/vocoder 29 train neural flow | 52.77 | 52.00 | 30.05 | N/A | 40.32 | 45.34 | 52.03 | 40.68 | 44.89 | 52.88 | 40.08 | 51.33 | 39.02 | 45.23 | 45.25 | 31.14 | **0.20** | 43.90 | 35.83 | 72.92 | 37.04 | 40.09 | 42.52 |
| 30 · OTO/vc 30 train GAN | 32.41 | 35.40 | 39.65 | N/A | 29.92 | 42.57 | 46.38 | 39.86 | 39.19 | 43.15 | 51.75 | 37.89 | 28.02 | 42.42 | 42.60 | 42.52 | 49.45 | 41.76 | 3.61 | 58.54 | 50.57 | 48.85 | 40.31 |
| 31 · OTO/vc 31 train diffusion | 56.72 | 47.87 | 56.32 | N/A | 57.23 | 56.46 | 56.88 | 56.89 | 56.70 | 54.50 | 56.65 | 56.94 | 56.34 | 56.32 | 56.37 | 57.07 | 55.91 | 56.71 | 51.63 | **0.12** | 66.94 | 56.70 | 53.68 |
| 32 · OTO/vc 32 train other | 39.02 | 21.59 | 15.37 | N/A | 7.78 | 23.84 | 27.90 | 15.29 | 20.41 | 39.82 | 13.54 | 18.71 | 32.92 | 37.43 | 42.96 | 31.65 | 51.42 | 41.21 | 32.89 | 34.62 | 0.60 | 15.65 | 26.89 |
| 33 · OTO/global 33 train tts | 44.16 | 3.90 | 4.39 | N/A | 1.81 | 3.44 | 1.98 | 2.00 | 3.21 | 1.77 | 3.24 | 4.14 | 44.37 | 38.79 | 48.86 | 22.28 | 46.15 | 45.28 | 23.38 | 22.42 | 9.59 | 12.07 | 18.44 |
| 34 · OTO/global 34 train vocoder | 22.21 | 35.57 | 19.90 | N/A | 21.75 | 24.89 | 16.89 | 45.24 | 32.89 | 11.16 | 58.64 | 27.40 | 12.13 | 6.17 | 6.51 | 3.43 | 5.82 | 6.67 | 13.04 | 32.86 | 33.00 | 32.98 | 22.34 |
| 35 · OTO/global 35 train vc | 42.45 | 27.95 | 16.64 | N/A | 12.97 | 23.87 | 41.92 | 17.20 | 22.75 | 41.68 | 27.82 | 20.62 | 28.09 | 33.85 | 42.04 | 28.08 | 44.67 | 41.88 | 9.76 | 5.13 | 1.32 | 3.15 | 25.42 |
| 36 · OTO/global 36 train codec | **1.50** | 36.15 | 21.18 | N/A | 21.88 | 27.69 | 15.06 | 37.87 | 31.29 | 6.06 | 46.48 | 29.68 | 35.30 | 16.86 | 34.46 | 24.62 | 18.30 | 31.27 | 10.66 | 43.96 | 43.08 | 39.86 | 27.30 |

¹ The 21 subset CSVs overlap, particularly in their bona fide samples. The mean gives each subset equal weight; it is not an EER on pooled independent trials. The four-full-set mean in the findings uses C-Full, T-Full, V-Full, and VC-Full only.

## Column key and test coverage

Every two-class subset uses the same 9,302 bona fide samples. The table below gives the remaining spoof count after preparation. The source CSVs are under `test/`.

| Column | Test CSV | Bona fide | Spoof |
| --- | --- | ---: | ---: |
| C-Full | `codec/full_codec.csv` | 9,302 | 10,000 |
| T-LLM | `tts/architecture/AR_LLM.csv` | 9,302 | 7,452 |
| T-RNN | `tts/architecture/AR_RNN.csv` | 9,302 | 7,176 |
| T-GAN | `tts/architecture/GAN.csv` | 9,302 | 0 |
| T-NAR | `tts/architecture/NAR_transformer.csv` | 9,302 | 9,959 |
| T-Diff | `tts/architecture/diffusion.csv` | 9,302 | 9,350 |
| T-Flow | `tts/architecture/flow_matching.csv` | 9,302 | 5,093 |
| T-Norm | `tts/architecture/normalizing_flow.csv` | 9,302 | 6,161 |
| T-Full | `tts/full_tts.csv` | 9,302 | 7,730 |
| T-Multi | `tts/speaker_split/multispeaker.csv` | 9,302 | 3,958 |
| T-Single | `tts/speaker_split/single_speaker.csv` | 9,302 | 953 |
| T-Zero | `tts/speaker_split/zero_shot.csv` | 9,302 | 8,719 |
| V-Classic | `vocoder/architecture/classical.csv` | 9,302 | 10,000 |
| V-AR | `vocoder/architecture/neural_AR.csv` | 9,302 | 9,284 |
| V-GAN | `vocoder/architecture/neural_GAN.csv` | 9,302 | 10,000 |
| V-Diff | `vocoder/architecture/neural_diffusion.csv` | 9,302 | 10,000 |
| V-Flow | `vocoder/architecture/neural_flow.csv` | 9,302 | 5,051 |
| V-Full | `vocoder/full_vocoder.csv` | 9,302 | 10,000 |
| VC-GAN | `voice_conversion/architecture/GAN.csv` | 9,302 | 10,000 |
| VC-Diff | `voice_conversion/architecture/diffusion.csv` | 9,302 | 10,000 |
| VC-Other | `voice_conversion/architecture/other.csv` | 9,302 | 10,000 |
| VC-Full | `voice_conversion/full_vc.csv` | 9,302 | 10,000 |

## Protocol and files

The prepared test collection has **170,905 unique audio paths** across 22 CSVs. The standalone `test/bonafide.csv` was excluded because bona fide samples are already in the per-subset CSVs. As agreed for training, the unavailable `raw_tts_examples_ru` and `multilingual_mtuci_speech` paths were excluded from prepared copies; counts per subset are in [test_manifest.json](test_evaluation/test_manifest.json).

Evaluation used `evaluation.dataset.EvalDataset` and the existing evaluation settings: 16 kHz mono, pre-emphasis, random crop/repeat padding to 64,600 samples, no window slicing or test-time augmentation, batch size 48, and 20 workers per process. Subsets were evaluated separately. The crop is random, so a new evaluation may produce slightly different numbers.

Source artifacts: [combined metrics](test_evaluation/metrics.csv), [machine-readable EER matrix](test_evaluation/eer_matrix.csv), and per-experiment folders `test_evaluation/01/` through `test_evaluation/36/` containing scores, metrics, and checkpoint paths.
