#!/usr/bin/env python3
"""Export all 32 saved scores for one audio without running the model again."""
import argparse
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.multisegment_results import load_audio_scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=['600m', '1b', '3b'])
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--audio-index', type=int)
    group.add_argument('--audio-path')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    item = load_audio_scores(ROOT / 'multi-segment-evaluation' / args.model,
                             args.audio_index, args.audio_path)
    with open(args.output, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['audio_index', 'audio_path', 'segment', 'start_sample', 'score_spoof', 'score_bonafide'])
        for i, (start, scores) in enumerate(zip(item['start_samples'], item['scores'])):
            writer.writerow([item['audio_index'], item['audio_path'], i + 1, int(start), *scores])


if __name__ == '__main__':
    main()
