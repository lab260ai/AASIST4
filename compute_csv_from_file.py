import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl
from tqdm import tqdm

from parse_json_single import compute_eer


def assign_labels_from_paths(df: pl.DataFrame, file_path_col: str = "audio_path") -> pl.DataFrame:
    """
    Assign labels based on file paths in the dataframe.
    Looks for keywords in paths: 'fake', 'spoof' -> 1, 'real', 'bonafide' -> 0
    """
    def get_label_from_path(path_str: str) -> int:
        path_lower = str(path_str).lower()
        if any(keyword in path_lower for keyword in ['fake', 'spoof']):
            return 1
        elif any(keyword in path_lower for keyword in ['real', 'bonafide']):
            return 0
        else:
            # Default: try to infer from filename patterns
            filename = Path(path_str).name.lower()
            if any(keyword in filename for keyword in ['fake', 'spoof', '_gen']):
                return 1
            elif any(keyword in filename for keyword in ['real', 'bonafide']):
                return 0
            # If can't determine, return -1 (will be skipped)
            return -1
    
    print("Assigning labels based on file paths...")
    labels = df[file_path_col].map_elements(get_label_from_path, return_dtype=pl.Int64)
    df = df.with_columns(labels.alias("label"))
    
    # Count assigned labels
    label_counts = df["label"].value_counts().sort("label")
    print("Label assignment summary:")
    for row in label_counts.iter_rows(named=True):
        label_val = row["label"]
        count = row["count"]
        if label_val == -1:
            print(f"  Unknown (skipped): {count}")
        else:
            label_name = "fake/spoof" if label_val == 1 else "real/bonafide"
            print(f"  {label_name} (label={label_val}): {count}")
    
    # Filter out unknown labels
    if -1 in label_counts["label"].to_list():
        original_count = len(df)
        df = df.filter(pl.col("label") != -1)
        print(f"Filtered out {original_count - len(df)} rows with unknown labels")
    
    return df



def compute_eer_from_csv(
    csv_file_paths,
    score_col: str = "score",
    label_col: Optional[str] = "label",
    file_path_col: str = "audio_path",
    dataset_root: Optional[str] = None,
    auto_assign_labels: bool = False,
):
    """
    Compute EER from one or more CSV files that contain scores and labels.
    If multiple files are provided, they will be concatenated.
    
    Args:
        csv_file_paths: Path to CSV file(s) or directory - can be a single Path or list of Paths
        score_col: Name of the column containing scores
        label_col: Name of the column containing labels (None if should be auto-assigned)
        file_path_col: Name of the column containing file paths (for auto-assigning labels)
        dataset_root: Path to dataset root (for using dataset-specific label functions)
        auto_assign_labels: If True and label_col is None, assign labels based on file paths
    """
    # Convert single path to list
    if isinstance(csv_file_paths, (str, Path)):
        csv_file_paths = [csv_file_paths]
    
    # Convert all to Path objects and handle directories
    all_csv_paths = []
    for p in csv_file_paths:
        p = Path(p)
        if p.is_dir():
            # Find all CSV files in directory
            csv_files = list(p.glob("*.csv"))
            if not csv_files:
                print(f"Warning: No CSV files found in directory {p}")
            all_csv_paths.extend(csv_files)
        elif p.is_file():
            all_csv_paths.append(p)
        else:
            raise FileNotFoundError(f"Path not found: {p}")
    
    if not all_csv_paths:
        raise ValueError("No CSV files found")
    
    csv_file_paths = all_csv_paths
    print(f"Found {len(csv_file_paths)} CSV file(s) to process")
    
    # Read and concatenate all CSV files
    dataframes = []
    for csv_path in csv_file_paths:
        print(f"Reading CSV: {csv_path}")
        df = pl.read_csv(csv_path)
        
        if score_col not in df.columns:
            raise ValueError(
                f"CSV {csv_path} must contain '{score_col}' column "
                f"(got columns: {list(df.columns)})"
            )
        
        # Check if labels need to be assigned
        if label_col is None or label_col not in df.columns:
            if auto_assign_labels or label_col is None:
                if file_path_col not in df.columns:
                    raise ValueError(
                        f"CSV {csv_path} must contain '{file_path_col}' column for auto-assigning labels "
                        f"(got columns: {list(df.columns)})"
                    )
                df = assign_labels_from_paths(df, file_path_col)
                label_col = "label"
            else:
                raise ValueError(
                    f"CSV {csv_path} must contain '{label_col}' column "
                    f"(got columns: {list(df.columns)})"
                )
        
        dataframes.append(df)
        print(f"  Loaded {df.height} rows from {csv_path.name}")
    
    # Concatenate all dataframes
    if len(dataframes) > 1:
        print(f"\nConcatenating {len(dataframes)} CSV files...")
        df = pl.concat(dataframes)
        print(f"Total rows after concatenation: {df.height}")
    else:
        df = dataframes[0]
    
    labels, inverted_labels, predicts = [], [], []
    
    print("\nProcessing rows...")
    for row in tqdm(df.iter_rows(named=True), total=df.height):
        score = row[score_col]
        label = row[label_col]
        
        # Convert label to int if it's string
        if isinstance(label, str):
            label = int(label.strip())
        else:
            label = int(label)
        
        labels.append(label)
        inverted_labels.append(abs(1 - label))
        predicts.append(float(score))
    
    if len(labels) == 0:
        print(f"Warning: No valid entries found in CSV files")
        return
    
    labels = np.array(labels)
    inverted_labels = np.array(inverted_labels)
    predicts = np.array(predicts)
    
    print(f"\nTotal samples: {len(labels)}")

    print(f"Labels distribution: {np.bincount(labels)}")
    
    # Compute EER
    eer, threshold = compute_eer(labels, predicts)
    inverted_eer, inverted_threshold = compute_eer(inverted_labels, predicts)
    
    print("=" * 50)
    if len(csv_file_paths) == 1:
        print(f"Results for: {csv_file_paths[0].name}")
    else:
        print(f"Results for concatenated files ({len(csv_file_paths)} files):")
        for csv_path in csv_file_paths:
            print(f"  - {csv_path.name}")
    print(f"EER: {eer * 100:.4f}%")
    print(f"Threshold: {threshold:.6f}")
    print(f"Inverted EER: {inverted_eer * 100:.4f}%")
    print(f"Inverted Threshold: {inverted_threshold:.6f}")
    print(f"Shape: labels={labels.shape}, predicts={predicts.shape}")
    print("=" * 50)
    
    return eer, threshold


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute EER from CSV file(s) or directory with CSV files. Multiple files will be concatenated."
    )
    parser.add_argument("csv_paths", nargs="+", help="Path(s) to CSV file(s) or directory with CSV files")
    parser.add_argument(
        "--score_col",
        default="score",
        help="Name of the column containing scores (default: score)"
    )
    parser.add_argument(
        "--label_col",
        default="label",
        help="Name of the column containing labels. Use 'None' to auto-assign from paths (default: label)"
    )
    parser.add_argument(
        "--file_path_col",
        default="audio_path",
        help="Name of the column containing file paths (for auto-assigning labels, default: audio_path)"
    )
    parser.add_argument(
        "--dataset_root",
        default=None,
        help="Path to dataset root (for dataset-specific label assignment, optional)"
    )
    parser.add_argument(
        "--auto_assign_labels",
        action="store_true",
        help="Auto-assign labels based on file paths if label column is missing"
    )
    
    args = parser.parse_args()
    
    # Handle None for label_col
    label_col = None if args.label_col.lower() == "none" else args.label_col
    
    compute_eer_from_csv(
        args.csv_paths,
        args.score_col,
        label_col,
        args.file_path_col,
        args.dataset_root,
        args.auto_assign_labels,
    )
