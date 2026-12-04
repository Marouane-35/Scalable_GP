#!/bin/bash
# One-command check on Linux / WSL: configure, build, run the C++ and Python self-checks.
#   bash scripts/self_check.sh
# Needs: g++, cmake >= 3.12, python3 with its headers, numpy and pybind11 (see README_HODLR_enhanced.md).
set -e
cd "$(dirname "$0")/.."
PY="$(command -v python3)"

# ---- check the Python side first, so a missing package is reported now and not after the C++ build
echo "=== Python used: $PY ($("$PY" --version 2>&1))"
missing=""
"$PY" -c "import numpy" 2>/dev/null || missing="$missing numpy"
"$PY" -c "import pybind11" 2>/dev/null || missing="$missing pybind11"
if [ -n "$missing" ]; then
    echo "ERROR: missing Python package(s):$missing"
    echo "  install them for this python3:   $PY -m pip install$missing"
    echo "  (outside a virtualenv, add --user; on Ubuntu 24.04 use a venv, see README_HODLR_enhanced.md)"
    exit 1
fi
PYINC="$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['include'])")"
if [ ! -f "$PYINC/Python.h" ]; then
    echo "ERROR: Python headers not found ($PYINC/Python.h)"
    echo "  install them:   sudo apt install -y python3-dev"
    exit 1
fi

# ---- build (a stale cache may point to another Python: reconfigure if the interpreter changed)
if [ -f build/CMakeCache.txt ] && ! grep -q "^Python_EXECUTABLE:[A-Z]*=$PY\$" build/CMakeCache.txt; then
    echo "=== build/ was configured with another Python: reconfiguring from scratch"
    rm -rf build
fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PY"
cmake --build build -j "$(nproc)"

if ! ls python/hodlr_enhanced*.so >/dev/null 2>&1; then
    echo "ERROR: the Python module was not built (no python/hodlr_enhanced*.so)."
    echo "  look for 'pybind11' or 'Python' warnings in:   rm -rf build && cmake -S . -B build"
    exit 1
fi

echo "=== C++ self-check"
./build/test_enhanced
echo "=== Python self-check"
"$PY" python/test/test_enhanced.py
echo "=== OK: HODLR_enhanced works on this machine"
