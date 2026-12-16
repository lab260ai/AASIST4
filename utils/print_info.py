import subprocess
import sys
import os
from datetime import datetime


def print_section(title):
    width = 67
    title_len = len(title)
    padding = (width - title_len) // 2
    print()
    print("═" * width)
    print(f"{' ' * padding}{title}{' ' * padding}")
    print("═" * width)
    print()


def get_commit_hash():
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except:
        return "Not a git repository"


def get_python_packages():
    try:
        result = subprocess.run([sys.executable, '-m', 'pip', 'list'],  capture_output=True, text=True, check=True)
        return result.stdout
    except:
        return "Failed to get package list"


def get_ffmpeg_version():
    try:
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, check=True)
        return result.stdout.split('\n')[0]  # First line only
    except:
        return "FFmpeg not found"


def get_nvidia_smi():
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True)
        return result.stdout
    except:
        return "NVIDIA-SMI not available"


def print_system_info():
    print_section("COMMIT HASH")
    print(get_commit_hash())

    print_section("PYTHON PACKAGES")
    print(get_python_packages())

    print_section("FFMPEG VERSION")
    print(get_ffmpeg_version())

    print_section("NVIDIA-SMI")
    print(get_nvidia_smi())
