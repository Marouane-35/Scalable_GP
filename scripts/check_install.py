"""Vérification rapide de l'installation (appelée à la fin de scripts/build.sh).

Construit trois matrices H² (N = 4000) et compare le produit H² au produit exact :
  1. arbre 2means, admissibilité géométrique, d = 10 (swissroll)
  2. arbre 2means, admissibilité kNN (k = 32), d = 10
  3. arbre box (points proxy), d = 3
Code de sortie 1 si une erreur dépasse 10 x tol.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import h2pack_gp  # noqa: E402
from hmbench import data  # noqa: E402

TOL = 1e-6
N = 4000
cas = [
    ("swissroll d=10, 2means, géométrique", data.make("swissroll", N, 10), dict(tree="2means")),
    ("swissroll d=10, 2means, kNN k=32   ", data.make("swissroll", N, 10), dict(tree="2means", knn=32)),
    ("uniforme  d=3,  box (points proxy) ", data.make("uniform", N, 3), dict(tree="box")),
]
ok = True
for nom, X, kw in cas:
    t0 = time.perf_counter()
    A = h2pack_gp.build(X, tol=TOL, **kw)
    tb = time.perf_counter() - t0
    err = h2pack_gp.matvec_error(A, n_rows=1000)
    mem = sum(h2pack_gp.memory_mb(A).values())
    bon = err < 10 * TOL
    ok &= bon
    print(f"{nom} : erreur {err:.1e} (tol {TOL:.0e}), mémoire {mem:6.1f} Mo, construction {tb:5.2f} s  "
          f"{'OK' if bon else 'ECHEC'}", flush=True)
    A.clean()
print("Installation OK" if ok else "Installation : au moins un test a échoué")
sys.exit(0 if ok else 1)
