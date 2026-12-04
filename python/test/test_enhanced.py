"""Self-check of the Python module hodlr_enhanced against numpy (dense), N = 1500.

    python python/test/test_enhanced.py          (from the root of HODLR_enhanced_V01, after the build)

Exit code 0 if every check passes.
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "build_win")]
if os.name == "nt":  # Windows build with MSYS2 (OpenMP runtime)
    os.add_dll_directory(os.environ.get("MSYS_BIN", r"C:\msys64\ucrt64\bin"))
import hodlr_enhanced as he  # noqa: E402

fails = 0


def check(ok, msg):
    global fails
    fails += not ok
    print(f"  [{' ok ' if ok else 'FAIL'}] {msg}")


def dense_k(X, Y, kernel, l, f):
    r2 = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    if kernel == "gaussian":
        k = np.exp(-r2 / (2 * l * l))
        dk = k * r2 / l ** 3
    elif kernel == "matern32":
        a = np.sqrt(3 * r2) / l
        k = (1 + a) * np.exp(-a)
        dk = a * a * np.exp(-a) / l
    else:
        a = np.sqrt(5 * r2) / l
        k = (1 + a + a * a / 3) * np.exp(-a)
        dk = a * a * (1 + a) * np.exp(-a) / (3 * l)
    return f * f * k, f * f * dk


rng = np.random.default_rng(0)
N, d = 1500, 5
X = rng.uniform(size=(N, d))
y = np.sin(4 * X[:, 0]) + X[:, 1] ** 2 + 0.1 * rng.standard_normal(N)
l, f, s = 0.5, 1.2, 1e-2
t0 = time.time()

for kernel in ("gaussian", "matern32", "matern52"):
    print(f"{kernel}:")
    K, D = dense_k(X, X, kernel, l, f)
    K = K + s * np.eye(N)
    Kinv = np.linalg.inv(K)
    a = Kinv @ y
    L = 0.5 * (y @ a + np.linalg.slogdet(K)[1] + N * np.log(2 * np.pi))
    Kf = (2 / f) * (K - s * np.eye(N))
    g = np.array([0.5 * (np.trace(Kinv @ M) - a @ M @ a) for M in (D, Kf, np.eye(N))])

    gp = he.GP(X, leaf_size=128, tree="2means", seed=1)
    gp.build(kernel, l=l, f=f, s=s, tol=1e-10, method="rrqr", with_grad=True)
    x = rng.standard_normal(N)
    check(np.linalg.norm(gp.matvec(x) - K @ x) / np.linalg.norm(K @ x) < 1e-8, "matvec (1-D, original order)")
    Xb = rng.standard_normal((N, 3))
    check(np.allclose(gp.matvec(Xb), K @ Xb, rtol=0, atol=1e-8 * np.abs(K @ Xb).max()), "matvec (N x 3)")
    check(np.linalg.norm(gp.matvec_dl(x) - D @ x) / np.linalg.norm(D @ x) < 1e-8, "dK/dl matvec")
    check(np.linalg.norm(gp.solve(y) - a) / np.linalg.norm(a) < 1e-6, "solve")
    r = gp.loss_grad(y, exact_trace=True)
    check(abs(r[0] - L) < 1e-8 * abs(L), f"loss {r[0]:.6e} vs dense {L:.6e}")
    err = np.max(np.abs(np.array(r[1:]) - g) / np.abs(g).max())
    check(err < 1e-5, f"gradient (exact trace) {np.array(r[1:])} vs dense {g}: {err:.1e}")
    r = gp.loss_grad(y, n_probes=64, seed=3)
    err = np.max(np.abs(np.array(r[1:]) - g) / np.abs(g).max())
    check(err < 0.1, f"gradient (Hutchinson, 64 probes): {err:.1e} (statistical)")

print("prediction:")
Xq = rng.uniform(size=(300, d))
Kc, _ = dense_k(X, Xq, "gaussian", l, f)
K, _ = dense_k(X, X, "gaussian", l, f)
K += s * np.eye(N)
mu = Kc.T @ np.linalg.solve(K, y)
var = f * f - np.sum(Kc * np.linalg.solve(K, Kc), axis=0)
gp = he.GP(X, leaf_size=128)
gp.build("gaussian", l=l, f=f, s=s, tol=1e-10, with_grad=False)
m, v = gp.predict(Xq, y)
check(np.abs(m - mu).max() < 1e-6 and np.abs(v - var).max() < 1e-6, f"mean / variance vs dense")
m2, v2 = gp.predict(Xq, y, include_noise=True)
check(np.allclose(v2, v + s), "include_noise adds s")

print("compression error and statistics (tol 1e-4):")
for method in ("rrqr", "rrqr_exact", "aca"):
    gp = he.GP(X, leaf_size=128)
    gp.build("gaussian", l=l, f=f, s=s, tol=1e-4, method=method, with_grad=False)
    Kh = gp.matvec(np.eye(N))
    e = np.linalg.norm(Kh - K) / np.linalg.norm(K)
    st = gp.stats()
    msg = f"{method:10s} error {e:.2e} (estimate {gp.estimate_error():.2e}), memory {st['memory_mb']:.1f} / {st['dense_mb']:.1f} MB, max ranks {st['max_rank']}"
    if method == "aca":
        print("  [info] " + msg)
    else:
        check(e <= 1e-4, msg)

print("errors are raised as Python exceptions:")
try:
    he.GP(X).build("unknown")
    check(False, "unknown kernel")
except (ValueError, RuntimeError) as ex:
    check(True, f"unknown kernel -> {type(ex).__name__}: {ex}")

print(f"\n{'all checks passed' if fails == 0 else f'{fails} check(s) FAILED'} ({time.time() - t0:.0f} s)")
sys.exit(1 if fails else 0)
