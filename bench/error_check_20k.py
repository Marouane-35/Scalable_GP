"""Re-measures the compression error at N = 20 000, d = 3, tol 1e-6 with 5000 rows and 3 seeds."""
import os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "build_win")]
if os.name == "nt":
    os.add_dll_directory(os.environ.get("MSYS_BIN", r"C:\msys64\ucrt64\bin"))
import hodlr_enhanced as he
X = np.random.default_rng(0).uniform(size=(20000, 3))
for m in ("rrqr", "aca"):
    gp = he.GP(X, leaf_size=256)
    gp.build("gaussian", l=0.2, f=1.0, s=1e-2, tol=1e-6, method=m, with_grad=False)
    e = [gp.estimate_error(5000, sd) for sd in (1, 2, 3)]
    print(m, " ".join(f"{v:.2e}" for v in e), f"mean {np.mean(e):.2e}", flush=True)
