"""Timing on N points of kin40k (default 10 000) (d = 8): rrqr vs aca, several tolerances.

    python bench/perf_kin40k.py path/to/kin40k.csv.gz [N] [tol1,tol2] [method1,method2]
"""
import os, sys, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "build_win")]
if os.name == "nt":
    os.add_dll_directory(os.environ.get("MSYS_BIN", r"C:\msys64\ucrt64\bin"))
import hodlr_enhanced as he
A = np.loadtxt(sys.argv[1], delimiter=",")
rng = np.random.default_rng(0); N = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
idx = rng.choice(len(A), N, replace=False)
X = A[idx, :8]; X = (X - X.mean(0)) / X.std(0)
TOLS = [float(t) for t in sys.argv[3].split(",")] if len(sys.argv) > 3 else (1e-3, 1e-4, 1e-5)
METHODS = sys.argv[4].split(",") if len(sys.argv) > 4 else ("rrqr", "aca")
for tol in TOLS:
    for m in METHODS:
        gp = he.GP(X, leaf_size=256)
        t = time.time()
        try:
            gp.build("gaussian", l=2.0, f=1.0, s=1e-2, tol=tol, method=m, with_grad=True)
        except RuntimeError:
            print(f"tol {tol:.0e} {m:5s} -> not positive definite ({time.time()-t:.0f} s)", flush=True)
            continue
        tb = time.time() - t
        st = gp.stats(); sd = gp.stats(True)
        print(f"tol {tol:.0e} {m:5s} build {tb:6.1f}s  mem K {st['memory_mb']:.0f} + dK {sd['memory_mb']:.0f} / dense {st['dense_mb']:.0f} MB  err {gp.estimate_error(500):.1e}  ranks {st['max_rank'][:3]}", flush=True)
