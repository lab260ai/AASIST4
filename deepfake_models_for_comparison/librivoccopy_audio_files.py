#!/usr/bin/env python3
"""
Script to filter JSON files from HUB_librivoc directory based on a list of filenames.

This script reads a text file containing audio filenames (one per line), processes each
JSON file in the source directory, extracts entries where the file path contains any of
the specified filenames, and saves filtered JSON files to the destination directory.

Usage:
    python librivoccopy_audio_files.py <source_dir> <filenames.txt> <dest_dir>

Arguments:
    source_dir: Path to HUB_librivoc directory containing JSON files
    filenames.txt: Path to text file with audio filenames (one per line)
    dest_dir: Path to destination directory where filtered JSON files will be saved
"""

import json
import sys
from pathlib import Path
from typing import Set, Dict, Any


def read_filenames(txt_path: Path) -> Set[str]:
    """
    Read audio filenames from a text file.
    
    Args:
        txt_path: Path to the text file containing filenames
        
    Returns:
        Set of filenames (including variants with _gen prefix)
    """
    filenames = set()
    
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            filename = line.strip()
            if filename:
                # Store original filename
                filenames.add(filename)
                
                if '.' in filename:
                    # Get stem (filename without extension)
                    stem = Path(filename).stem
                    extension = Path(filename).suffix
                    
                    # Add stem for matching
                    filenames.add(stem)
                    
                    # Add variant with _gen prefix: original.wav -> original_gen.wav
                    gen_filename = f"{stem}_gen{extension}"
                    filenames.add(gen_filename)
                    filenames.add(Path(gen_filename).stem)  # Also add stem of _gen variant
    
    return filenames


def filter_json_entries(json_data: Dict[str, Any], filenames: Set[str]) -> Dict[str, Any]:
    """
    Filter JSON entries where the key (file path) contains any of the specified filenames.
    Matches both exact filenames and variants with _gen prefix before extension.
    
    Args:
        json_data: Original JSON data as dictionary
        filenames: Set of filenames to match (including _gen variants)
        
    Returns:
        Filtered dictionary with matching entries
    """
    filtered_data = {}
    
    for key, value in json_data.items():
        # Extract filename from the path
        path = Path(key)
        file_name = path.name
        file_stem = path.stem
        
        # Check if filename or stem matches any in the set
        # This will match both:
        # - 1034_121119_000010_000004.wav (exact match)
        # - 1034_121119_000010_000004_gen.wav (with _gen prefix)
        if file_name in filenames or file_stem in filenames:
            filtered_data[key] = value
    
    return filtered_data


def process_json_files(source_dir: Path, filenames: Set[str], dest_dir: Path) -> None:
    """
    Process all JSON files in source directory and save filtered versions to dest_dir.
    
    Args:
        source_dir: Directory containing JSON files
        filenames: Set of filenames to match
        dest_dir: Destination directory for filtered JSON files
    """
    source_path = Path(source_dir)
    dest_path = Path(dest_dir)
    
    if not source_path.exists():
        print(f"Error: Source directory {source_dir} does not exist!")
        return
    
    # Create destination directory if it doesn't exist
    dest_path.mkdir(parents=True, exist_ok=True)
    
    # Find all JSON files
    json_files = list(source_path.glob('*.json'))
    
    if not json_files:
        print(f"No JSON files found in {source_dir}")
        return
    
    print(f"Processing {len(json_files)} JSON file(s)...")
    
    total_entries = 0
    total_filtered = 0
    
    for json_file in json_files:
        try:
            # Read JSON file
            with open(json_file, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            original_count = len(json_data)
            total_entries += original_count
            
            # Filter entries
            filtered_data = filter_json_entries(json_data, filenames)
            filtered_count = len(filtered_data)
            total_filtered += filtered_count
            
            # Save filtered JSON to destination
            dest_file = dest_path / json_file.name
            with open(dest_file, 'w', encoding='utf-8') as f:
                json.dump(filtered_data, f, indent=4, ensure_ascii=False)
            
            print(f"  {json_file.name}: {original_count} -> {filtered_count} entries")
            
        except json.JSONDecodeError as e:
            print(f"  Error reading {json_file.name}: Invalid JSON - {e}")
        except Exception as e:
            print(f"  Error processing {json_file.name}: {e}")
    
    print(f"\nTotal: {total_entries} entries processed, {total_filtered} entries matched")


def main():
    """Main function."""
    if len(sys.argv) != 4:
        print("Usage: python librivoccopy_audio_files.py <source_dir> <filenames.txt> <dest_dir>")
        print("\nExample:")
        print("  python librivoccopy_audio_files.py /path/to/HUB_librivoc filenames.txt /path/to/destination")
        sys.exit(1)
    
    source_dir = Path(sys.argv[1])
    filenames_txt = Path(sys.argv[2])
    dest_dir = Path(sys.argv[3])
    
    # Validate inputs
    if not source_dir.exists():
        print(f"Error: Source directory '{source_dir}' does not exist!")
        sys.exit(1)
    
    if not filenames_txt.exists():
        print(f"Error: Filenames file '{filenames_txt}' does not exist!")
        sys.exit(1)
    
    # Read filenames from text file
    print(f"Reading filenames from {filenames_txt}...")
    filenames = read_filenames(filenames_txt)
    print(f"Found {len(filenames)} unique filenames in the list.")
    
    # Process JSON files
    process_json_files(source_dir, filenames, dest_dir)
    
    print("\nDone!")


if __name__ == '__main__':
    main()
