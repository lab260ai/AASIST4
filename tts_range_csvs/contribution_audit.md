# Dataset Contribution Audit

## Conclusion

Output labels are copied directly from the source `bonafide_spoof` column. The imbalance is primarily caused by very large spoof-only or spoof-heavy datasets, not inferred relabeling.

In `1984–2025`, SpeechFake, SPMIS, and multilingual MTUCI speech contribute **5,981,837 spoof rows**, or **76.17%** of all spoof rows.

## Largest spoof contributors by range

| Range | #1 | #2 | #3 | #4 | #5 |
|---|---|---|---|---|---|
| 1984–2020 | SpeechFake: 970,366 | multilingual MTUCI: 278,622 | CFAD: 200,100 | WavFake: 134,266 | CVoiceFake: 114,592 |
| 1984–2021 | SpeechFake: 1,960,189 | multilingual MTUCI: 468,611 | CFAD: 200,100 | DDSD: 157,200 | WavFake: 134,266 |
| 1984–2022 | SpeechFake: 2,295,935 | multilingual MTUCI: 468,611 | CFAD: 231,600 | DDSD: 183,400 | XMAD: 144,055 |
| 1984–2023 | SpeechFake: 2,516,366 | multilingual MTUCI: 584,876 | SPMIS: 539,370 | CFAD: 231,600 | VoxCelebSpoof: 202,550 |
| 1984–2024 | SpeechFake: 3,181,945 | SPMIS: 1,495,437 | multilingual MTUCI: 1,203,431 | CFAD: 231,600 | XMAD: 207,429 |
| 1984–2025 | SpeechFake: 3,181,945 | SPMIS: 1,495,437 | multilingual MTUCI: 1,304,455 | CFAD: 231,600 | XMAD: 207,429 |

## Largest bona fide contributors by range

| Range | #1 | #2 | #3 | #4 | #5 |
|---|---|---|---|---|---|
| 1984–2020 | SpeechFake: 288,994 | raw TTS examples RU: 271,248 | CFAD: 115,897 | multilingual NDA: 76,831 | DECRO: 33,701 |
| 1984–2021 | SpeechFake: 288,994 | raw TTS examples RU: 271,248 | CFAD: 115,897 | multilingual NDA: 76,831 | DECRO: 33,701 |
| 1984–2022 | SpeechFake: 288,994 | raw TTS examples RU: 271,248 | XMAD: 160,656 | CFAD: 115,897 | multilingual NDA: 76,831 |
| 1984–2023 | SpeechFake: 288,994 | raw TTS examples RU: 271,248 | XMAD: 160,656 | CFAD: 115,897 | multilingual NDA: 76,831 |
| 1984–2024 | SpeechFake: 288,994 | raw TTS examples RU: 271,248 | XMAD: 160,656 | CFAD: 115,897 | multilingual NDA: 76,831 |
| 1984–2025 | SpeechFake: 288,994 | raw TTS examples RU: 271,248 | XMAD: 160,656 | CFAD: 115,897 | multilingual NDA: 76,831 |

## Validation/test exclusion audit

The generated files explicitly exclude the user-specified validation and test datasets. Annotation-name matches include HDS, the listed ADD and ASVspoof variants, LibriVoc, CDADD, DFAAD/DFADD, ElevenLabs ours, EmoFake, in-the-wild, OpenSTT++, Sonar, synthetic dysarthria, and Wukong.

The datasets that had contributed rows before this correction were `librivoc`, `cd-add`, `dfadd`, `ours_11labs_TEST_SUBSET`, `sonar`, `synthetic_dysathria`, and `wukong`. Their rows have now been removed from every range CSV.

## Label-integrity notes

- No path-name or system-name heuristic was used to assign spoof versus bona fide.
- Generic systems such as `TTS`, `unknown`, and opaque attack IDs were excluded rather than guessed.
- Voice-conversion-only names were excluded. Mixed pipelines containing a dated TTS component retain their source spoof label.
- Separate generated or augmented files remain separate samples; content-level deduplication was not performed.
