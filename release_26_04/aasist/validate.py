"""
ASVspoof 2019 LA dev inference + EER. Preprocessing matches `data/datasets/base_datasets.py`
(eval: no codec, no augmentations).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd
import torch
import torchaudio

AASIST_ROOT = Path(__file__).resolve().parents[2]
RELEASE_26 = Path(__file__).resolve().parents[1]
AASIST_PKG = Path(__file__).resolve().parent

sys.path.insert(0, str(AASIST_ROOT))
sys.path.insert(0, str(RELEASE_26))
sys.path.insert(0, str(AASIST_PKG))

from model import SpectraAASIST  # noqa: E402
from threshold import calculate_eer  # noqa: E402
from utils import format_label, load_audio, pad_random  # noqa: E402


def preprocess_waveform(
    audio_path: str,
    *,
    sr: int = 16000,
    max_audio_length: int = 64400,
) -> torch.Tensor:
    audio, file_sr = load_audio(audio_path)
    if audio.ndim < 2:
        audio = audio.unsqueeze(0)
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    if file_sr != sr:
        audio = torchaudio.transforms.Resample(file_sr, sr)(audio)
    audio = torchaudio.functional.preemphasis(audio)
    audio = pad_random(audio, max_audio_length)
    if audio.ndim > 1:
        audio = audio.squeeze()
    return audio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata",
        type=Path,
        default=AASIST_ROOT / "local/metadata/asvspoof2019_dev.csv",
        help="CSV with columns audio_path, label",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=".",
        help="HF hub id, local snapshot dir, or path passed to SpectraAASIST.from_pretrained",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for quick tests")
    parser.add_argument("--scores-out", type=Path, default=None, help="Optional path to save scores CSV")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    df = pd.read_csv(args.metadata)
    if args.max_samples is not None:
        df = df.head(args.max_samples).copy()

    labels: list[int] = []
    for _, row in df.iterrows():
        y = format_label(row["label"])
        if y is None:
            raise ValueError(f"Unknown label: {row['label']!r}")
        labels.append(y)

    device = torch.device(args.device)
    model = SpectraAASIST.from_pretrained(args.checkpoint).to(device).eval()

    scores: list[float] = []
    paths = df["audio_path"].tolist()
    bs = max(1, args.batch_size)

    with torch.inference_mode():
        for start in range(0, len(paths), bs):
            batch_paths = paths[start : start + bs]
            waves = [preprocess_waveform(p) for p in batch_paths]
            x = torch.stack(waves, dim=0).to(device)
            logits = model(x)
            # index 1 = bonafide logit (see model card)
            scores.extend(logits[:, 1].float().cpu().tolist())

    out = pd.DataFrame(
        {"audio_path": paths, "label": labels, "score_bonafide": scores}
    )
    eer, thr = calculate_eer(out, score_col="score_bonafide", label_col="label")
    print(f"EER: {eer * 100:.4f} %  (threshold ~ {thr:.6f})  n={len(out)}")

    if args.scores_out is not None:
        args.scores_out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.scores_out, index=False)


if __name__ == "__main__":
    main()
