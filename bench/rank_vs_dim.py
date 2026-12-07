"""HODLR (rrqr) when the dimension grows: rank of the off-diagonal blocks, memory, build time, error.

Uniform points in [0,1]^d, Gaussian kernel with l = sqrt(d/24): the mean of r^2/(2 l^2) is 2 whatever d, as for
kin40k with l = 2 on standardised data, s = 1e-2, tol 1e-6.

    python bench/rank_vs_dim.py [N] [d1,d2,...]
    python bench/rank_vs_dim.py [N] file.csv     real data: all columns, standardised, random subsample of N
                                                 rows, l = sqrt(d/2) (same mean of r^2/(2 l^2) = 2)
"""
import os, sys, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "build_win")]
if os.name == "nt":
    os.add_dll_directory(os.environ.get("MSYS_BIN", r"C:\msys64\ucrt64\bin"))
import hodlr_enhanced as he
LS = float(os.environ.get("LSCALE", "1"))   # multiplies l (e.g. LSCALE=0.5 for a shorter kernel)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
arg = sys.argv[2] if len(sys.argv) > 2 else "1,2,3,4,5,6,8"
if arg.endswith(".csv"):
    Z = np.loadtxt(arg, delimiter=",", skiprows=1)
    Z = Z[np.random.default_rng(0).choice(len(Z), N, replace=False)]
    cases = [((Z - Z.mean(0)) / Z.std(0), LS * np.sqrt(Z.shape[1] / 2))]
else:
    cases = [(np.random.default_rng(0).uniform(size=(N, d)), LS * np.sqrt(d / 24)) for d in map(int, arg.split(","))]
print(f"N={N}  tol=1e-6  rrqr  gaussian  s=1e-2  leaf=256  threads={os.environ.get('OMP_NUM_THREADS', os.cpu_count())}", flush=True)
print("d  l      build_s  mem_%dense  max_rank_level1(block N/2)  max_rank_level2  err", flush=True)
for X, l in cases:
    d = X.shape[1]
    gp = he.GP(X, leaf_size=256, tree="2means", seed=0)
    t = time.time()
    gp.build("gaussian", l=l, f=1.0, s=1e-2, tol=1e-6, method="rrqr", with_grad=False)
    tb = time.time() - t
    st = gp.stats()
    mr = st["max_rank"]
    print(f"{d}  {l:.3f}  {tb:7.1f}  {100*st['memory_mb']/st['dense_mb']:9.1f}  "
          f"{mr[0]:6d} / {N//2}  {mr[1] if len(mr) > 1 else 0:6d} / {N//4}  {gp.estimate_error(1000):.1e}",
          flush=True)
