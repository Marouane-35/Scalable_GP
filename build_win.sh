#!/bin/bash
# Local Windows build (MSYS2 ucrt64 g++, Windows Python 3.13). The Linux / WSL build uses CMake (README).
set -e
cd "$(dirname "$0")"
export PATH=/c/msys64/ucrt64/bin:$PATH
PY=$(cygpath -u "$(python -c "import sys;print(sys.base_prefix)")")
PYINC=$(cygpath -u "$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])")")
PB=$(cygpath -u "$(python -c "import pybind11;print(pybind11.get_include())")")
SUF=$(python -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
PYLIB=$(python -c "import sys;print('python%d%d'%sys.version_info[:2])")
SRC="src/HODLR_Matrix.cpp src/LowRank.cpp src/LowRank_RRQR.cpp src/HODLR_Node.cpp src/HODLR.cpp src/HODLR_NonSPD.cpp src/HODLR_SPD.cpp src/KDTree.cpp src/Ordering.cpp src/GP_HODLR.cpp"
FLAGS="-std=c++17 -O3 -DNDEBUG -DUSE_DOUBLE -fopenmp -Iinclude -Ithird_party/eigen"
mkdir -p build_win
mkdir -p build_win/obj
for f in $SRC; do g++ $FLAGS -c $f -o build_win/obj/$(basename $f .cpp).o & done; wait
rm -f build_win/test_enhanced.exe; g++ $FLAGS tests/test_enhanced.cpp build_win/obj/*.o -o build_win/test_enhanced.exe &
g++ $FLAGS -shared -static-libgcc -static-libstdc++ -I"$PYINC" -I"$PB" python/wrapper/pyhodlr_enhanced.cpp build_win/obj/*.o -L"$PY" -l$PYLIB -o build_win/hodlr_enhanced$SUF &
wait || exit 1
echo "built: build_win/test_enhanced.exe build_win/hodlr_enhanced$SUF"
