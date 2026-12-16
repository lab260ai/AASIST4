#!/usr/bin/env python3
"""
Test script to convert a single m4a file to opus and verify it can be loaded with soundfile.
"""

import argparse
import sys
import os
from pathlib import Path
from pydub import AudioSegment
import soundfile as sf
import numpy as np

def convert_and_test(filename: str) -> bool:
    """
    Convert a single m4a file to opus and test loading it with soundfile.

    Args:
        filename: Path to input m4a file

    Returns:
        True if conversion and loading successful, False otherwise
    """
    input_path = Path(filename)

    if not input_path.exists():
        print(f"Error: File not found: {filename}")
        return False

    if input_path.suffix.lower() != '.m4a':
        print(f"Warning: File is not .m4a: {filename}")

    # Create output filename (same directory, .opus extension)
    output_path = input_path.with_suffix('.opus')

    print(f"Converting: {input_path} -> {output_path}")

    try:
        # Load and convert the m4a file
        audio = AudioSegment.from_file(str(input_path), format="m4a")

        # Convert to mono and 16kHz
        audio = audio.set_channels(1)  # Convert to mono
        audio = audio.set_frame_rate(16000)  # Set to 16kHz

        # Export as opus
        audio.export(str(output_path), format="opus", bitrate="32k")

        print(f"✓ Successfully converted to: {output_path}")

    except Exception as e:
        print(f"✗ Error during conversion: {e}")
        return False

    # Test loading with soundfile
    print(f"Testing loading with soundfile.read: {output_path}")

    try:
        data, sample_rate = sf.read(str(output_path))

        print(f"✓ Successfully loaded with soundfile.read")
        print(f"  - Sample rate: {sample_rate} Hz")
        print(f"  - Shape: {data.shape}")
        print(f"  - Data type: {data.dtype}")
        print(f"  - Duration: {len(data) / sample_rate:.2f} seconds")

        # Verify it's mono (1D array or shape[1] == 1)
        if data.ndim == 1:
            print(f"  - Channels: 1 (mono)")
        elif data.ndim == 2:
            if data.shape[1] == 1:
                print(f"  - Channels: 1 (mono)")
            else:
                print(f"  - Warning: Expected mono but got {data.shape[1]} channels")

        # Verify sample rate is 16kHz
        if sample_rate == 16000:
            print(f"  - ✓ Sample rate is correct (16kHz)")
        else:
            print(f"  - ✗ Warning: Expected 16kHz but got {sample_rate} Hz")

        # Check data range
        if np.issubdtype(data.dtype, np.floating):
            print(f"  - Data range: [{data.min():.4f}, {data.max():.4f}]")
        else:
            print(f"  - Data range: [{data.min()}, {data.max()}]")

        return True

    except Exception as e:
        print(f"✗ Error loading with soundfile.read: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Convert a single m4a file to opus and test loading it with soundfile"
    )
    parser.add_argument(
        "filename",
        type=str,
        help="Path to input m4a file"
    )

    args = parser.parse_args()
    print(sf.read(str(args.filename)))
    return

    success = convert_and_test(args.filename)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
