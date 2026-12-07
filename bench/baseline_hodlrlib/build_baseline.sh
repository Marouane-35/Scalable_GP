#!/bin/bash
# Builds the ORIGINAL HODLRlib (commit 9bf03b7, sources taken from git, not modified) as the Python module
# hodlrlib_orig, with the compiler flags of its own CMakeLists (-O3 -funroll-loops -ffast-math -fopenmp), plus -DNDEBUG as in build_win.sh.
# Output: bench/baseline_hodlrlib/build/hodlrlib_orig<ext>. Needs the git history (commit 9bf03b7).
#   Windows: MSYS2 ucrt64 g++ and Windows Python (as build_win.sh)    Linux / WSL: g++, python3-dev, pybind11
set -e
cd "$(dirname "$0")"
ROOT=../..
PYTHON=${PYTHON:-python3}; $PYTHON -c "import sys" 2>/dev/null || PYTHON=python
rm -rf src_9bf03b7 && mkdir -p src_9bf03b7 build
git -C $ROOT archive 9bf03b7 src include | tar -x -C src_9bf03b7
PB=$($PYTHON -c "import pybind11;print(pybind11.get_include())")
PYINC=$($PYTHON -c "import sysconfig;print(sysconfig.get_paths()['include'])")
SUF=$($PYTHON -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
FLAGS="-std=c++17 -O3 -DNDEBUG -funroll-loops -ffast-math -ffinite-math-only -fopenmp -DUSE_DOUBLE -Isrc_9bf03b7/include -I$ROOT/third_party/eigen"
SRC="src_9bf03b7/src/HODLR_Matrix.cpp src_9bf03b7/src/LowRank.cpp src_9bf03b7/src/HODLR_Node.cpp src_9bf03b7/src/HODLR.cpp
     src_9bf03b7/src/HODLR_NonSPD.cpp src_9bf03b7/src/HODLR_SPD.cpp src_9bf03b7/src/KDTree.cpp"
if [ -n "$MSYSTEM" ] || [ "$OS" = "Windows_NT" ]; then
    export PATH=/c/msys64/ucrt64/bin:$PATH
    PB=$(cygpath -u "$PB"); PYINC=$(cygpath -u "$PYINC")
    PYDIR=$(cygpath -u "$($PYTHON -c "import sys;print(sys.base_prefix)")")
    PYLIB=$($PYTHON -c "import sys;print('python%d%d'%sys.version_info[:2])")
    LINK="-static-libgcc -static-libstdc++ -L$PYDIR -l$PYLIB"
else
    FLAGS="$FLAGS -fPIC"; LINK=""
fi
g++ $FLAGS -shared -I"$PYINC" -I"$PB" pyhodlrlib_orig.cpp $SRC $LINK -o build/hodlrlib_orig$SUF
echo "built: bench/baseline_hodlrlib/build/hodlrlib_orig$SUF"
