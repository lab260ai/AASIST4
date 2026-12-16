import argparse
import json
from pathlib import Path


def compute_accuracy(json_path, threshold=0.0):
    """
    Compute accuracy metrics from a JSON file.

    Args:
        json_path: Path to JSON file with structure {"/path/to/file": score, ...}
        threshold: Threshold value to compare scores against (default: 0.0)

    Returns:
        tuple: (count_above_threshold, total_count)
    """
    json_path = Path(json_path)

    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    with open(json_path, 'r') as f:
        scores = json.load(f)

    total_count = len(scores)
    count_above_threshold = sum(1 for score in scores.values() if score > threshold)

    return count_above_threshold, total_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute accuracy metrics from JSON scores")
    parser.add_argument("json_path", help="Path to JSON file with scores")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="Threshold value (default: 0.0)")
    args = parser.parse_args()

    count_above, total = compute_accuracy(args.json_path, args.threshold)

    print(f"Total number of elements: {total}")
    print(f"Number of elements above threshold ({args.threshold}): {count_above}")
    print(f"Percentage above threshold: {count_above / total * 100:.2f}%")
