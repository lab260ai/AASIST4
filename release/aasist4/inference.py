"""Score audio files with AASIST4 and write a CSV.

    python inference.py speech.wav
    python inference.py path/to/dir --out scores.csv --device cuda --window all

Columns: path, score (bona fide logit; higher = more likely genuine), label.
"""
import argparse
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import AASIST4  # noqa: E402

AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".webm")


def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                files += [os.path.join(root, n) for n in sorted(names) if n.lower().endswith(AUDIO_EXT)]
        else:
            files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="audio files and/or directories")
    ap.add_argument("--model", default="lab260/AASIST4", help="hub id or local directory")
    ap.add_argument("--out", default=None, help="output CSV (default: print to stdout)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--window", choices=["start", "all"], default="start")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    model = AASIST4.from_pretrained(args.model).eval().to(args.device)
    thr = model.threshold if args.threshold is None else args.threshold
    files = collect(args.inputs)
    out = open(args.out, "w", newline="") if args.out else sys.stdout
    writer = csv.writer(out)
    writer.writerow(["path", "score", "label"])
    for i in range(0, len(files), args.batch_size):
        chunk = files[i:i + args.batch_size]
        for path, s in zip(chunk, model.score(chunk, window=args.window, batch_size=args.batch_size)):
            writer.writerow([path, f"{s:.4f}", "bonafide" if s >= thr else "spoof"])
        if args.out:
            print(f"\r{min(i + args.batch_size, len(files))}/{len(files)}", end="", file=sys.stderr)
    if args.out:
        out.close()
        print(f"\nwrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
