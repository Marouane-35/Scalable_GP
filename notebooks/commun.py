"""Fonctions communes aux notebooks : chemins, chargement des modules, données, erreur exacte."""
import os
import sys
import time

import numpy as np


def racine():
    """Dossier HODLR_enhanced_V01 (cherché en remontant depuis le dossier courant)."""
    d = os.path.abspath(os.getcwd())
    while not os.path.exists(os.path.join(d, "README_HODLR_enhanced.md")):
        p = os.path.dirname(d)
        if p == d:
            raise RuntimeError("dossier HODLR_enhanced_V01 introuvable : lancer le notebook depuis le dépôt")
        d = p
    return d


ROOT = racine()
if os.name == "nt":                       # DLL de MinGW (build_win.sh) ; inutile sous Linux / WSL
    os.add_dll_directory(os.environ.get("MSYS_BIN", r"C:\msys64\ucrt64\bin"))
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "build_win"),
                os.path.join(ROOT, "bench", "baseline_hodlrlib", "build")]

import hodlr_enhanced as he  # noqa: E402

try:
    import hodlrlib_orig as ho  # bibliothèque d'origine (bench/baseline_hodlrlib/build_baseline.sh)
except ImportError:
    ho = None

CASP = os.environ.get("CASP_CSV", "")
for _c in (CASP, os.path.join(os.path.dirname(ROOT), "bench_phase1", "data", "CASP_9d.csv"),
           os.path.join(ROOT, "data", "CASP_9d.csv")):
    if _c and os.path.exists(_c):
        CASP = _c
        break


def uniforme(N, d, seed=0):
    return np.random.default_rng(seed).uniform(size=(N, d))


def casp(N, seed=0):
    """N points de CASP_9d.csv (9 descripteurs, pas de cible), centrés-réduits. None si le fichier manque.
    Chemin : variable d'environnement CASP_CSV, sinon ../bench_phase1/data/CASP_9d.csv, sinon data/."""
    if not os.path.exists(CASP):
        return None
    A = np.loadtxt(CASP, delimiter=",", skiprows=1)
    A = A[np.random.default_rng(seed).choice(len(A), N, replace=False)]
    return (A - A.mean(0)) / A.std(0)


def noyau(X, Y, l, f=1.0):
    r2 = (X * X).sum(1)[:, None] + (Y * Y).sum(1)[None, :] - 2 * X @ Y.T
    return f * f * np.exp(-np.maximum(r2, 0) / (2 * l * l))


def erreur_exacte(matvec, X, l, f=1.0, s=1e-2, bloc=1024):
    """||K~ - K||_F / ||K||_F exacte : K~ est formée colonne par colonne avec matvec (même calcul pour les deux
    bibliothèques). Les points X sont dans l'ordre attendu par matvec."""
    N = len(X)
    num = den = 0.0
    for a in range(0, N, bloc):
        b = min(N, a + bloc)
        E = np.zeros((N, b - a))
        E[np.arange(a, b), np.arange(b - a)] = 1
        Kt = np.asarray(matvec(E))
        K = noyau(X, X[a:b], l, f)
        K[np.arange(a, b), np.arange(b - a)] += s
        num += ((Kt - K) ** 2).sum()
        den += (K ** 2).sum()
    return np.sqrt(num / den)


def chrono(fn, *a, **k):
    t = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t
