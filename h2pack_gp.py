"""Couche Python au-dessus de pyh2pack (H2Pack modifié).

    import numpy as np, h2pack_gp
    X = np.random.rand(20000, 10)
    A = h2pack_gp.build(X, kernel="Matern52_ND", l=0.5, tol=1e-6, tree="2means", knn=32)
    y = A.matvec(np.random.randn(len(X)))                  # produit K y, en O(N)
    f = h2pack_gp.sample_gaussian(A, rng=np.random.default_rng(0))   # vecteur ~ N(0, K)

Les options des phases 2 et 3 (FPS, vérification, repli, admissibilité kNN) sont lues par H2Pack dans des
variables d'environnement H2P_* au moment de la construction : build() les règle pour vous.
"""
import os

import numpy as np
import pyh2pack

KERNELS = ("Gaussian_ND", "Exponential_ND", "Matern32_ND", "Matern52_ND")
# valeurs par défaut des variables H2P_* dans le code C (H2Pack_build_with_sample_point.c, H2Pack_partition.c)
_C_DEFAULTS = {"H2P_SAMPLE_FPS": "1", "H2P_SAMPLE_VERIF": "1", "H2P_SAMPLE_FALLBACK": "1",
               "H2P_SAMPLE_TOL_FACTOR": "20", "H2P_ADM_KNN": "0", "H2P_ADM_KNN_THR": "30"}


def build(X, kernel="Gaussian_ND", l=None, tol=1e-6, tree="2means", adm_alpha=1.0,
          knn=0, knn_thr=30, tol_factor=20, fps=True, verif=True, fallback=True,
          jit=True, verbose=False):
    """Construit la matrice H² de K(X, X).

    X          : tableau (N, d) des points
    kernel     : "Gaussian_ND" (exp(-l r²)), "Exponential_ND", "Matern32_ND", "Matern52_ND"
    l          : paramètre du noyau au sens de H2Pack (défaut : 2/d, protocole du projet)
    tol        : tolérance relative visée pour le produit matrice-vecteur
    tree       : "2means" (recommandé), "pca", "apd" ou "box" (d <= 3, points proxy)
    adm_alpha  : coefficient d'admissibilité géométrique (ignoré si knn > 0) ; 0,5 à 1 recommandé
    knn        : 0 = admissibilité géométrique ; k > 0 = admissibilité par voisins avec k voisins (32)
    knn_thr    : seuil de l'admissibilité kNN, en pourcent (30)
    tol_factor : tolérance de chaque base en pourcent de tol (20 ; 5 pour kNN sur des données difficiles)
    fps, verif, fallback : nouvelle méthode des sample points (désactiver les trois = méthode d'origine)
    jit        : True = blocs B et D recalculés à chaque produit (peu de mémoire)
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X doit être de taille (N, d)")
    N, d = X.shape
    if kernel not in KERNELS:
        raise ValueError(f"noyau inconnu {kernel!r}, choisir parmi {KERNELS}")
    if l is None:
        l = 2.0 / d
    if not 1 <= int(tol_factor) <= 100:
        raise ValueError("tol_factor doit être entre 1 et 100 (pourcent)")
    env = {
        "H2P_SAMPLE_FPS": "1" if fps else "0",
        "H2P_SAMPLE_VERIF": "1" if verif else "0",
        "H2P_SAMPLE_FALLBACK": "1" if fallback else "0",
        "H2P_SAMPLE_TOL_FACTOR": str(int(tol_factor)),
        "H2P_ADM_KNN": str(int(knn)),
        "H2P_ADM_KNN_THR": str(int(knn_thr)),
    }
    if verbose:
        env["H2P_SAMPLE_VERBOSE"] = "1"
    old = {k: os.environ.get(k) for k in list(env) + ["H2P_SAMPLE_VERBOSE"]}
    # une valeur égale au défaut du code C est retirée de l'environnement (H2Pack affiche un message
    # « Overriding parameter » pour chaque variable définie)
    for k in old:
        if k in env and env[k] != _C_DEFAULTS.get(k):
            os.environ[k] = env[k]
        else:
            os.environ.pop(k, None)
    try:
        kw = dict(kernel=kernel, krnl_dim=1, pt_coord=np.ascontiguousarray(X.T), pt_dim=d,
                  JIT_mode=1 if jit else 0, rel_tol=tol, krnl_param=np.array([float(l)]))
        if tree == "box":
            if d > 3:
                raise ValueError("l'arbre box est limité à d <= 3 : utiliser 2means, pca ou apd")
            A = pyh2pack.H2Mat(sample_pt=0, tree="box", **kw)
        else:
            A = pyh2pack.H2Mat(sample_pt=1, tree=tree, adm_alpha=float(adm_alpha), **kw)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return A


def memory_mb(A):
    """Mémoire des bases U, des couplages B et des blocs denses D (Mo ; en mode JIT, B et D ne sont pas
    stockés : c'est la taille qu'ils auraient)."""
    st = A.get_statistic()
    return {k: st[f"size_{k}"] * 8 / 2**20 for k in ("U", "B", "D")}


def matvec_error(A, x=None, n_rows=2000, seed=0):
    """Erreur relative du produit H² sur les n_rows premières lignes, comparée au produit exact."""
    N = A.get_statistic().get("n_point", None) or len(x)
    if x is None:
        x = np.random.default_rng(seed).standard_normal(N)
    y = A.matvec(x)
    z = A.direct_matvec(x, 0, n_rows - 1)
    return float(np.linalg.norm(y[:n_rows] - z) / np.linalg.norm(z))


def sample_gaussian(A, z=None, rng=None, nugget=1e-6, k_max=300, tol=1e-6):
    """Vecteur gaussien f ~ N(0, K + nugget I) par f = (K + nugget I)^{1/2} z, avec z ~ N(0, I).

    Méthode de Krylov du rapport (méthode 1) : base orthonormale Q de {z, Kz, ..., K^{k-1} z}
    (réorthogonalisée deux fois), U = Qᵀ K Q (k x k), f ≈ Q U^{1/2} Qᵀ z. On s'arrête quand f varie de
    moins de tol (relatif) entre deux itérations, ou à k_max. Seuls des produits K v sont utilisés.

    La convergence dépend du conditionnement de K + nugget I (racine carrée près de 0) : test N=2000,
    Matérn 5/2, erreur vs racine dense = 1e-3 à k=100 et 3e-6 à k=400 avec nugget 1e-8 ;
    6e-5 à k=100 et 1e-9 à k=200 avec nugget 1e-4. Augmenter nugget ou k_max si besoin.
    """
    rng = rng or np.random.default_rng()
    N = A.get_statistic().get("n_point", None) if z is None else len(z)
    if z is None:
        z = rng.standard_normal(N)
    mv = lambda v: A.matvec(v) + nugget * v
    nz = np.linalg.norm(z)
    Q = [z / nz]
    KQ = [mv(Q[0])]
    f_old = None
    for k in range(1, k_max + 1):
        Qm = np.array(Q).T
        U = Qm.T @ np.array(KQ).T
        U = 0.5 * (U + U.T)
        w, V = np.linalg.eigh(U)
        w = np.clip(w, 0.0, None)
        f = Qm @ (V @ (np.sqrt(w) * (V.T @ (Qm.T @ z))))
        if f_old is not None and np.linalg.norm(f - f_old) <= tol * np.linalg.norm(f):
            return f
        f_old = f
        v = KQ[-1].copy()
        for _ in range(2):
            v -= Qm @ (Qm.T @ v)
        nv = np.linalg.norm(v)
        if nv < 1e-14 * nz:
            return f
        Q.append(v / nv)
        KQ.append(mv(Q[-1]))
    return f
