#!/usr/bin/env python3
"""
Convert arrow files to CSV and concatenate into a single file.
"""
import os
import glob
import pandas as pd
from pathlib import Path

try:
    import pyarrow as pa
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False
    try:
        from datasets import Dataset
        HAS_DATASETS = True
    except ImportError:
        HAS_DATASETS = False


def read_arrow_file(file_path):
    """Read an Arrow stream file and return a pandas DataFrame."""
    if HAS_PYARROW:
        # Use RecordBatchStreamReader for Arrow stream format
        try:
            with open(file_path, 'rb') as f:
                reader = pa.ipc.RecordBatchStreamReader(f)
                table = reader.read_all()
                df = table.to_pandas()
                return df
        except Exception as e:
            # Fallback: try with datasets library if available
            if HAS_DATASETS:
                try:
                    dataset = Dataset.from_file(file_path)
                    return dataset.to_pandas()
                except Exception:
                    pass
            raise e
    elif HAS_DATASETS:
        # Use datasets library
        dataset = Dataset.from_file(file_path)
        return dataset.to_pandas()
    else:
        raise ImportError(
            "Neither pyarrow nor datasets library is available. "
            "Please install one: pip install pyarrow or pip install datasets"
        )


def convert_arrow_to_csv(arrow_dir, output_csv_path):
    """
    Convert all arrow files in a directory to CSV and concatenate them.

    Args:
        arrow_dir: Directory containing arrow files
        output_csv_path: Path to output CSV file
    """
    arrow_dir = Path(arrow_dir)

    # Find all arrow files
    arrow_files = sorted(glob.glob(str(arrow_dir / "*.arrow")))
    if not arrow_files:
        raise ValueError(f"No arrow files found in {arrow_dir}")

    print(f"Found {len(arrow_files)} arrow files:")
    for f in arrow_files:
        print(f"  - {os.path.basename(f)}")

    # Read and concatenate all arrow files
    dataframes = []
    for arrow_file in arrow_files:
        print(f"\nReading {os.path.basename(arrow_file)}...")
        try:
            df = read_arrow_file(arrow_file)
            print(f"  Shape: {df.shape}")
            print(f"  Columns: {list(df.columns)}")
            dataframes.append(df)
        except Exception as e:
            print(f"  Error reading {arrow_file}: {e}")
            raise

    # Concatenate all dataframes
    print(f"\nConcatenating {len(dataframes)} dataframes...")
    combined_df = pd.concat(dataframes, ignore_index=True)
    print(f"Combined shape: {combined_df.shape}")

    # Save to CSV
    print(f"\nSaving to {output_csv_path}...")
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_csv_path, index=False)
    print(f"Done! Saved {len(combined_df)} rows to {output_csv_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(
            "Usage: python convert_arrow_to_csv.py "
            "<arrow_directory> [output_csv_path]"
        )
        print("\nExample:")
        print(
            "  python convert_arrow_to_csv.py "
            "/path/to/arrow/files /path/to/output.csv"
        )
        sys.exit(1)

    arrow_dir = sys.argv[1]
    if len(sys.argv) > 2:
        output_csv = sys.argv[2]
    else:
        output_csv = str(Path(arrow_dir) / "combined_output.csv")

    convert_arrow_to_csv(arrow_dir, output_csv)
