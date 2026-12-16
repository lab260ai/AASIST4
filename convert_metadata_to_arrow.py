import argparse
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

from utils.formating import format_label

def convert_csv_to_arrow(csv_path: Path, output_path: Path) -> None:
    df = pd.read_csv(csv_path)
    required_columns = {"audio_path", "label"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"{csv_path}: missing required columns {sorted(missing)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df["label"] = df["label"].apply(lambda x: format_label(x))
    table = pa.Table.from_pandas(df, preserve_index=False)
    with pa.OSFile(str(output_path), "wb") as sink:
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert dataset metadata CSV files to Arrow files (one file per dataset)."
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=Path("local/metadata"),
        help="Directory with source CSV metadata files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for generated Arrow files. Default: same as metadata-dir.",
    )
    parser.add_argument(
        "--pattern",
        default="**/*.csv",
        help="Glob pattern for metadata files inside metadata-dir.",
    )
    args = parser.parse_args()

    metadata_dir = args.metadata_dir
    if not metadata_dir.exists():
        raise FileNotFoundError(f"metadata dir not found: {metadata_dir}")

    output_dir = args.output_dir or metadata_dir
    csv_files = sorted(metadata_dir.glob(args.pattern))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {metadata_dir} by pattern '{args.pattern}'"
        )

    converted = 0
    for csv_path in csv_files:
        rel_path = csv_path.relative_to(metadata_dir)
        arrow_path = (output_dir / rel_path).with_suffix(".arrow")
        convert_csv_to_arrow(csv_path, arrow_path)
        converted += 1
        print(f"[ok] {csv_path} -> {arrow_path}")

    print(f"Converted {converted} metadata files to Arrow.")


if __name__ == "__main__":
    main()
