"""Example: train a Gaussian process with hodlr_enhanced (Adam on the hyperparameters), then predict.

    python python/example/train_gp.py data.csv          # CSV: d input columns, last column = target
    python python/example/train_gp.py                   # synthetic data (no file)

Parameters (l, f, s) are optimised through softplus: (l, f, s) = softplus(theta), as in HiGP, and the
loss is divided by N (the same scaling as HiGP's .grad x 1/N). At every step the HODLR matrices of K and
dK/dl are rebuilt (l changes), then loss_grad gives the exact loss and the gradient (Hutchinson traces).
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "build_win")]
if os.name == "nt":
    os.add_dll_directory(os.environ.get("MSYS_BIN", r"C:\msys64\ucrt64\bin"))
import hodlr_enhanced as he  # noqa: E402

# ---------------------------------------------------------------- settings
KERNEL = "gaussian"      # "gaussian", "matern32", "matern52"
METHOD = "rrqr"          # "rrqr" (error control, sampled), "rrqr_exact", "aca" (fastest, no guarantee)
TOL = 1e-6               # relative Frobenius tolerance of every compressed block
TREE = "2means"
LEAF = 256
N_PROBES = 32            # Hutchinson probes for the traces of the gradient
STEPS, LR = 30, 0.05     # Adam
N_TRAIN_MAX = 20000


def softplus(t):
    return np.log1p(np.exp(-np.abs(t))) + np.maximum(t, 0)


def inv_softplus(x):
    return x + np.log(-np.expm1(-x))


def build_safely(gp, l, f, s, tol, with_grad, max_retries=3):
    """build(); if the compressed K is not positive definite (the noise s became too small for the
    tolerance), retry with tol / 10, at most max_retries times. Returns the tolerance used (kept for the
    next steps, since s usually keeps decreasing)."""
    for _ in range(max_retries + 1):
        try:
            gp.build(KERNEL, l=l, f=f, s=s, tol=tol, method=METHOD, with_grad=with_grad)
            return tol
        except RuntimeError as ex:
            if "positive definite" not in str(ex):
                raise
            print(f"  K not positive definite at tol {tol:.0e} (s = {s:.2e}): retrying with tol {tol / 10:.0e}")
            tol /= 10
    raise RuntimeError("K stays indefinite even at tol %.0e: increase s (noise floor)" % tol)


def load(path):
    if path is None:
        rng = np.random.default_rng(0)
        X = rng.uniform(size=(6000, 4))
        y = np.sin(4 * X[:, 0]) * np.cos(3 * X[:, 1]) + X[:, 2] ** 2 + 0.05 * rng.standard_normal(len(X))
        return X, y
    A = np.loadtxt(path, delimiter=",", skiprows=0 if open(path).readline()[0].isdigit() else 1)
    return A[:, :-1], A[:, -1]


def main():
    X, y = load(sys.argv[1] if len(sys.argv) > 1 else None)
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(X))
    n_test = min(len(X) // 5, 5000)
    te, tr = idx[:n_test], idx[n_test:][:N_TRAIN_MAX]
    mu_x, sd_x = X[tr].mean(0), X[tr].std(0)
    sd_x[sd_x == 0] = 1
    mu_y, sd_y = y[tr].mean(), y[tr].std()
    Xtr, Xte = (X[tr] - mu_x) / sd_x, (X[te] - mu_x) / sd_x
    ytr = (y[tr] - mu_y) / sd_y
    N, d = Xtr.shape
    print(f"N_train = {N}, N_test = {len(te)}, d = {d}, kernel {KERNEL}, method {METHOD}, tol {TOL}")

    gp = he.GP(Xtr, leaf_size=LEAF, tree=TREE, seed=0)   # the tree is built once
    theta = inv_softplus(np.array([np.sqrt(d) / 2, 1.0, 0.1]))   # initial (l, f, s)
    m, v = np.zeros(3), np.zeros(3)
    tol = TOL
    for it in range(1, STEPS + 1):
        l, f, s = softplus(theta)
        t0 = time.time()
        tol = build_safely(gp, l, f, s, tol, with_grad=True)
        L, gl, gf, gs = gp.loss_grad(ytr, n_probes=N_PROBES, seed=it)
        g = np.array([gl, gf, gs]) / N * (1 / (1 + np.exp(-theta)))   # chain rule of softplus, / N
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        theta -= LR * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
        st = gp.stats()
        print(f"step {it:3d}  L/N = {L / N:+.5f}  l = {l:.4f}  f = {f:.4f}  s = {s:.5f}  "
              f"({time.time() - t0:.1f} s, memory {st['memory_mb']:.0f} / {st['dense_mb']:.0f} MB)", flush=True)

    l, f, s = softplus(theta)
    tol = build_safely(gp, l, f, s, tol, with_grad=False)
    mean, var = gp.predict(Xte, ytr, include_noise=True)
    pred = mean * sd_y + mu_y
    rmse = np.sqrt(np.mean((pred - y[te]) ** 2))
    print(f"\ntest RMSE = {rmse:.4f}  (std of y: {y[te].std():.4f}),  mean predictive std = {np.sqrt(var).mean() * sd_y:.4f}")
    print(f"compression error estimate ||K_hodlr - K||_F / ||K||_F ~ {gp.estimate_error():.1e}")


if __name__ == "__main__":
    main()
