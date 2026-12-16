#!/usr/bin/env python3
"""
Script to recursively convert m4a files to opus format (16kHz mono).
"""

import argparse
from pathlib import Path
from pydub import AudioSegment
import logging
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def convert_m4a_to_opus(input_path: str, output_path: str) -> tuple[str, bool]:
    """
    Convert a single m4a file to opus format (16kHz mono).

    Args:
        input_path: Path to input m4a file
        output_path: Path to output opus file

    Returns:
        Tuple of (input_path, success_flag)
    """
    try:
        # Load the m4a file
        audio = AudioSegment.from_file(input_path, format="m4a")

        # Convert to mono and 16kHz
        audio = audio.set_channels(1)  # Convert to mono
        audio = audio.set_frame_rate(16000)  # Set to 16kHz

        # Export as opus
        audio.export(output_path, format="opus", bitrate="32k")

        return (input_path, True)
    except Exception as e:
        logger.error(f"Error converting {input_path}: {e}")
        return (input_path, False)


def find_m4a_files(directory: str) -> list:
    """
    Recursively find all m4a files in a directory.

    Args:
        directory: Root directory to search

    Returns:
        List of paths to m4a files
    """
    m4a_files = []
    directory_path = Path(directory)

    if not directory_path.exists():
        logger.error(f"Directory does not exist: {directory}")
        return m4a_files

    # Recursively find all .m4a files
    for m4a_file in directory_path.rglob("*.m4a"):
        m4a_files.append(str(m4a_file))

    logger.info(f"Found {len(m4a_files)} m4a files in {directory}")
    return m4a_files


def convert_directory(
    input_dir: str, output_dir: str = None, num_workers: int = 4
) -> None:
    """
    Recursively convert all m4a files in a directory to opus format.

    Args:
        input_dir: Input directory containing m4a files
        output_dir: Output directory (if None, converts in-place)
        num_workers: Number of parallel worker threads
    """
    m4a_files = find_m4a_files(input_dir)

    if not m4a_files:
        logger.warning(f"No m4a files found in {input_dir}")
        return

    input_path = Path(input_dir)

    # Prepare conversion tasks
    conversion_tasks = []
    for m4a_file in m4a_files:
        m4a_path = Path(m4a_file)

        if output_dir is None:
            # In-place conversion: replace .m4a with .opus in the same location
            opus_path = m4a_path.with_suffix('.opus')
        else:
            # Preserve directory structure relative to input_dir
            relative_path = m4a_path.relative_to(input_path)
            opus_path = Path(output_dir) / relative_path.with_suffix('.opus')

            # Create output directory if it doesn't exist
            opus_path.parent.mkdir(parents=True, exist_ok=True)

        conversion_tasks.append((str(m4a_path), str(opus_path)))

    converted_count = 0
    failed_count = 0

    # Use ThreadPoolExecutor for parallel conversion
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks
        futures = [
            executor.submit(
                convert_m4a_to_opus, input_path, output_path
            )
            for input_path, output_path in conversion_tasks
        ]

        # Process completed tasks with progress bar
        with tqdm(
            total=len(conversion_tasks), desc="Converting files"
        ) as pbar:
            for future in as_completed(futures):
                input_path, success = future.result()
                if success:
                    converted_count += 1
                else:
                    failed_count += 1
                pbar.update(1)

    msg = (
        f"Conversion complete: {converted_count} successful, "
        f"{failed_count} failed"
    )
    logger.info(msg)


def main():
    parser = argparse.ArgumentParser(
        description="Recursively convert m4a files to opus format (16kHz mono)"
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Input directory containing m4a files"
    )
    parser.add_argument(
        "output_dir",
        type=str,
        nargs="?",
        default=None,
        help="Output directory (if not specified, converts in-place)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel worker threads (default: 4)"
    )

    args = parser.parse_args()

    convert_directory(
        args.input_dir, args.output_dir, num_workers=args.workers
    )


if __name__ == "__main__":
    main()
