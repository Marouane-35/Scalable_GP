"""How accurate are the GP quantities (loss, gradient, prediction) at a given compression tolerance?

    python bench/accuracy_vs_tol.py [N] [d]          (default N = 3000, d = 4; dense reference in numpy)

Relative errors against the dense computation, for a smooth target y, s = 1e-2 and 1e-1.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "build_win")]
if os.name == "nt":
    os.add_dll_directory(os.environ.get("MSYS_BIN", r"C:\msys64\ucrt64\bin"))
import hodlr_enhanced as he  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
d = int(sys.argv[2]) if len(sys.argv) > 2 else 4
rng = np.random.default_rng(0)
X = rng.uniform(size=(N, d))
y = np.sin(4 * X[:, 0]) * np.cos(3 * X[:, 1]) + X[:, 2] ** 2 + 0.05 * rng.standard_normal(N)
Xq = rng.uniform(size=(500, d))
l, f = 0.5, 1.0
r2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
k = np.exp(-r2 / (2 * l * l))
D = f * f * k * r2 / l ** 3
del r2
kq = np.exp(-((X[:, None, :] - Xq[None, :, :]) ** 2).sum(-1) / (2 * l * l))

print(f"N = {N}, d = {d}, gaussian l = {l}, relative errors vs dense")
print(f"{'s':>6} {'tol':>6} {'method':>6} | {'loss':>8} {'grad l':>8} {'grad f':>8} {'grad s':>8} {'mean':>8} {'var':>8}")
for s in (1e-2, 1e-1):
    K = f * f * k + s * np.eye(N)
    Kinv = np.linalg.inv(K)
    a = Kinv @ y
    L = 0.5 * (y @ a + np.linalg.slogdet(K)[1] + N * np.log(2 * np.pi))
    Kf = (2 / f) * (K - s * np.eye(N))
    g = np.array([0.5 * (np.trace(Kinv @ M) - a @ M @ a) for M in (D, Kf, np.eye(N))])
    mu = f * f * kq.T @ a
    var = f * f - f ** 4 * np.sum(kq * (Kinv @ kq), axis=0)
    for tol in (1e-4, 1e-6, 1e-8):
        for method in ("rrqr", "aca"):
            gp = he.GP(X, leaf_size=128)
            try:
                gp.build("gaussian", l=l, f=f, s=s, tol=tol, method=method, with_grad=True)
            except RuntimeError:
                print(f"{s:6.0e} {tol:6.0e} {method:>6} | not positive definite")
                continue
            r = gp.loss_grad(y, exact_trace=True)
            m, v = gp.predict(Xq, y)
            eg = np.abs(np.array(r[1:]) - g) / np.abs(g)
            print(f"{s:6.0e} {tol:6.0e} {method:>6} | {abs(r[0] - L) / abs(L):8.1e} {eg[0]:8.1e} {eg[1]:8.1e} {eg[2]:8.1e} "
                  f"{np.linalg.norm(m - mu) / np.linalg.norm(mu):8.1e} {np.abs(v - var).max() / f ** 2:8.1e}", flush=True)
