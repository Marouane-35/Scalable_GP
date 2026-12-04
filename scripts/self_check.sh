#!/bin/bash
# One-command check on Linux / WSL: configure, build, run the C++ and Python self-checks.
#   bash scripts/self_check.sh
# Needs: g++, cmake >= 3.12, python3 with numpy and pybind11 (see README_HODLR_enhanced.md).
set -e
cd "$(dirname "$0")/.."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python3)"
cmake --build build -j "$(nproc)"
echo "=== C++ self-check"
./build/test_enhanced
echo "=== Python self-check"
python3 python/test/test_enhanced.py
echo "=== OK: HODLR_enhanced works on this machine"
