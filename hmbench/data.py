"""Jeux de données. Tous renvoient un tableau (N, d) de float64.

- uniform(N, d)           : uniforme dans [0,1]^d (protocole de Mohamed Chabani)
- curved(N, d, m)         : variété COURBE de dimension intrinsèque m plongée dans R^d
                            (z ~ U[0,1]^m, p = (z, 0.5 sin(2 pi z)) dans R^{2m}, rotation aléatoire
                            dans R^d, mise dans [0,1]^d par un seul facteur d'échelle) ; d >= 2m.
                            La courbure empêche la PCA globale de « voir » la variété directement.
- swissroll(N, d)         : swissroll (dimension intrinsèque 2) plongé dans R^d, même recette que
                            datasets/swissroll/make_swissroll.py du dépôt de Mohamed (d >= 3).
- casp(N)                 : CASP (UCI, 9 variables), centré-réduit colonne par colonne comme
                            H2P_benchmark_dataset.py --standardize ; N points tirés sans remise.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "data")


def _rotation(d, rng):
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    return Q * np.sign(np.diag(R))


def _to_unit_box(X):
    """Translation par coordonnée + un seul facteur d'échelle (conserve la forme)."""
    x_min = X.min(axis=0)
    scale = (X.max(axis=0) - x_min).max()
    return (X - x_min) / scale


def uniform(N, d, seed=0):
    return np.random.default_rng([seed, d, N]).uniform(size=(N, d))


def curved(N, d, m=2, seed=0):
    if d < 2 * m:
        raise ValueError(f"curved : il faut d >= 2m (d={d}, m={m})")
    rng = np.random.default_rng([seed, d, N, m, 7])
    z = rng.uniform(size=(N, m))
    P = np.zeros((N, d))
    P[:, :m] = z
    P[:, m:2 * m] = 0.5 * np.sin(2 * np.pi * z)
    return _to_unit_box(P @ _rotation(d, rng).T)


def swissroll(N, d=10, seed=0):
    if d < 3:
        raise ValueError("swissroll : d >= 3")
    rng = np.random.default_rng([seed, d, N, 3])
    t = 1.5 * np.pi * (1.0 + 2.0 * rng.uniform(size=N))
    h = 21.0 * rng.uniform(size=N)
    P = np.zeros((N, d))
    P[:, 0], P[:, 1], P[:, 2] = t * np.cos(t), h, t * np.sin(t)
    return _to_unit_box(P @ _rotation(d, rng).T)


_CASP = None


def casp(N, seed=0):
    global _CASP
    if _CASP is None:
        X = np.loadtxt(os.path.join(DATA_DIR, "CASP_9d.csv"), delimiter=",", skiprows=1)
        _CASP = (X - X.mean(axis=0)) / X.std(axis=0)
    if N > _CASP.shape[0]:
        raise ValueError(f"CASP n'a que {_CASP.shape[0]} points")
    rng = np.random.default_rng([seed, 9, N])
    return _CASP[np.sort(rng.choice(_CASP.shape[0], N, replace=False))]


def make(name, N, d, seed=0):
    """name : 'uniform', 'curved2' (m = 2), 'swissroll', 'casp'."""
    if name == "uniform":
        return uniform(N, d, seed)
    if name.startswith("curved"):
        return curved(N, d, int(name[6:] or 2), seed)
    if name == "swissroll":
        return swissroll(N, d, seed)
    if name == "casp":
        if d != 9:
            raise ValueError("CASP : d = 9")
        return casp(N, seed)
    raise ValueError(name)
