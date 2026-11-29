#!/usr/bin/env bash
# Compile H2Pack (bibliothèque C) et son interface Python pyh2pack, dans le dossier du dépôt.
#   bash scripts/build.sh            # depuis la racine du dépôt
#   MARCH=x86-64-v3 bash scripts/build.sh
# MARCH : architecture cible de gcc. "native" (défaut) = optimisé pour la machine qui compile ;
# l'image Docker utilise x86-64-v3 (AVX2) pour pouvoir tourner sur d'autres machines.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MARCH="${MARCH:-native}"
JOBS="$(nproc 2>/dev/null || echo 4)"

# -march est changé le temps de la compilation seulement : les fichiers suivis par git sont restaurés à la fin
MK="${ROOT}/H2Pack-master/src/common.make"
SP="${ROOT}/H2Pack-master/pyh2pack/setup.py"
cp "${MK}" "${MK}.orig"; cp "${SP}" "${SP}.orig"
trap 'mv -f "${MK}.orig" "${MK}"; mv -f "${SP}.orig" "${SP}"' EXIT

echo "== H2Pack : compilation (march=${MARCH}, ${JOBS} processus)"
cd "${ROOT}/H2Pack-master/src"
sed -i "s/-march=[A-Za-z0-9_.-]*/-march=${MARCH}/" common.make
make -f GCC-OpenBLAS.make clean >/dev/null 2>&1 || true
make -f GCC-OpenBLAS.make -j"${JOBS}" install

echo "== pyh2pack : compilation de l'interface Python"
cd "${ROOT}/H2Pack-master/pyh2pack"
sed -i "s/-march=[A-Za-z0-9_.-]*/-march=${MARCH}/" setup.py
rm -rf build
python setup.py build_ext --inplace

echo "== vérification"
cd "${ROOT}"
PYTHONPATH="${ROOT}/H2Pack-master/pyh2pack:${ROOT}:${PYTHONPATH:-}" python scripts/check_install.py
