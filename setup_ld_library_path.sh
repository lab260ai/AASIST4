#!/bin/bash
# Script to set up LD_LIBRARY_PATH for PyTorch with CUDA libraries

# Find all NVIDIA library directories
NVIDIA_LIB_DIRS=$(find /usr/local/lib/python3.10/dist-packages/nvidia -type d -name "lib" | tr '\n' ':')

# Add cusparselt library
CUSPARSELT_DIR="/usr/local/lib/python3.10/dist-packages/cusparselt/lib"

# Set LD_LIBRARY_PATH
export LD_LIBRARY_PATH="${NVIDIA_LIB_DIRS}${CUSPARSELT_DIR}:${LD_LIBRARY_PATH}"

# Print for debugging
echo "LD_LIBRARY_PATH has been set"
echo "Number of NVIDIA library directories found: $(find /usr/local/lib/python3.10/dist-packages/nvidia -type d -name "lib" | wc -l)"

