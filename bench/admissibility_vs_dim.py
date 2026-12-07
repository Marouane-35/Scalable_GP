"""Weak vs strong admissibility on the top off-diagonal block K12 of a HODLR matrix, when d grows (numpy only).

K12 couples the two halves of the point cloud (median split). We compare:
  - HODLR (weak admissibility): K12 stored as U V^T, with its numerical rank r12;
  - H-matrix (strong admissibility, eta): K12 cut into cluster pairs; a pair is admissible
    (low rank) if max(diam) <= eta * dist (bounding boxes), else split again; at the leaves, dense.
Both formats get the same guarantee ||K12 - approx||_F <= tol ||K12||_F: every far block of the H-matrix is
truncated at the same absolute threshold tol ||K12||_F / sqrt(n_far).
Reported: share of K12 stored dense (near field), memory of each format (% of dense K12), rank of K12 and
rank of its near-field part (what a direct factorization has to pay, at the same threshold).
Ranks come from the truncated SVD, i.e. the minimum possible.

    python bench/admissibility_vs_dim.py [N] [d1,d2,...] [eta]        uniform points in [0,1]^d, l = sqrt(d/24)
    python bench/admissibility_vs_dim.py [N] file.csv [eta]           real data (all columns, standardised,
                                                                      random subsample of N rows), l = sqrt(d/2)
In both cases the mean of r^2/(2 l^2) is 2 (as kin40k with l = 2 on standardised data).
"""
import os, sys, numpy as np
LS = float(os.environ.get("LSCALE", "1"))   # multiplies l (e.g. LSCALE=0.5 for a shorter kernel)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
arg = sys.argv[2] if len(sys.argv) > 2 else "1,2,3,4,6,8"
eta = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
TOL, LEAF = 1e-6, 64


def rank_abs(A, thr):
    """smallest k with ||A - A_k||_F <= thr"""
    if A.size == 0:
        return 0
    s = np.linalg.svd(A, compute_uv=False)
    tail = np.append(np.sqrt(np.cumsum((s ** 2)[::-1]))[::-1], 0.0)   # tail[k] = ||A - A_k||_F
    return int(np.nonzero(tail <= thr)[0][0])


def tree(idx, X):
    """median split along the widest coordinate; returns (idx, children)"""
    if len(idx) <= LEAF:
        return (idx, [])
    P = X[idx]
    c = np.argmax(P.max(0) - P.min(0))
    o = idx[np.argsort(P[:, c], kind="stable")]
    h = len(o) // 2
    return (o, [tree(o[:h], X), tree(o[h:], X)])


def adm(X, a, b):
    Pa, Pb = X[a], X[b]
    la, ha, lb, hb = Pa.min(0), Pa.max(0), Pb.min(0), Pb.max(0)
    diam = max(np.linalg.norm(ha - la), np.linalg.norm(hb - lb))
    gap = np.maximum(0, np.maximum(la - hb, lb - ha))
    return diam <= eta * np.linalg.norm(gap)


def partition(X, ta, tb, near, far):
    a, ca = ta; b, cb = tb
    if adm(X, a, b):
        far.append((a, b))
    elif not ca or not cb:
        near.append((a, b))
    else:
        for x in ca:
            for y in cb:
                partition(X, x, y, near, far)


def kern(X, a, b, l):
    A, B = X[a], X[b]
    D2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-np.maximum(D2, 0) / (2 * l * l))


def run(X, l, label):
    root = tree(np.arange(len(X)), X)
    t1, t2 = root[1]
    I1, I2 = t1[0], t2[0]
    pos1 = {g: i for i, g in enumerate(I1)}; pos2 = {g: i for i, g in enumerate(I2)}
    K12 = kern(X, I1, I2, l)
    m, n = K12.shape
    nrm = np.linalg.norm(K12)
    r12 = rank_abs(K12, TOL * nrm)
    near, far = [], []
    partition(X, t1, t2, near, far)
    n_near = sum(len(a) * len(b) for a, b in near)
    Knear = np.zeros_like(K12)
    for a, b in near:
        ia = [pos1[g] for g in a]; ib = [pos2[g] for g in b]
        Knear[np.ix_(ia, ib)] = K12[np.ix_(ia, ib)]
    r_near = rank_abs(Knear, TOL * nrm) if n_near else 0
    thr = TOL * nrm / np.sqrt(max(len(far), 1))
    mem_h = n_near
    for a, b in far:
        r = rank_abs(kern(X, a, b, l), thr)
        mem_h += min(r * (len(a) + len(b)), len(a) * len(b))
    mem_hodlr = min(r12 * (m + n), m * n)
    print(f"{label:>6}  {100*n_near/(m*n):6.1f}  {len(far):5d}  {r12:8d}  {r_near:9d}  "
          f"{100*mem_hodlr/(m*n):11.1f}  {100*mem_h/(m*n):10.1f}", flush=True)


print(f"N={N} (K12: {N//2} x {N//2})  gaussian  tol={TOL}  leaf={LEAF}  eta={eta}", flush=True)
print("     d  near_%  n_far  rank_K12  rank_near  HODLR_mem_%  Hmat_mem_%  (mem in % of dense K12)", flush=True)
if arg.endswith(".csv"):
    Z = np.loadtxt(arg, delimiter=",", skiprows=1)
    Z = Z[np.random.default_rng(0).choice(len(Z), N, replace=False)]
    Z = (Z - Z.mean(0)) / Z.std(0)
    run(Z, LS * np.sqrt(Z.shape[1] / 2), f"csv{Z.shape[1]}")
else:
    for d in [int(v) for v in arg.split(",")]:
        X = np.random.default_rng(0).uniform(size=(N, d))
        run(X, LS * np.sqrt(d / 24), str(d))
