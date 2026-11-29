"""
Swiss roll (variete de dimension 2) plonge dans R^10 puis tourne aleatoirement.

  t ~ U(1.5 pi, 4.5 pi), h ~ U(0, 21)        (parametrage de sklearn.make_swiss_roll)
  p = (t cos t, h, t sin t, 0, ..., 0) dans R^10
  x = Q p, Q matrice orthogonale aleatoire 10 x 10
  puis mise dans [0,1]^10 : x <- (x - min_k) / s, une translation par coordonnee et un seul
  facteur s = plus grande etendue des coordonnees (toutes les distances sont divisees par s)

La rotation et la mise a l'echelle conservent la forme : la matrice noyau est celle du swiss
roll 3D a l'echelle 1/s, mais aucune coordonnee n'est nulle. Aucun bruit n'est ajoute.

Fichier ecrit a cote de ce script : swissroll_10d.csv (N lignes, colonnes x1..x10).
"""
import os

import numpy as np

N = 300_000
D_AMBIENT = 10
SEED = 0

HERE = os.path.dirname(os.path.abspath(__file__))


def random_rotation(d, rng):
    """Matrice orthogonale aleatoire uniforme (QR d'une gaussienne, signes corriges)."""
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    return Q * np.sign(np.diag(R))


def main():
    rng = np.random.default_rng(SEED)
    t = 1.5 * np.pi * (1.0 + 2.0 * rng.uniform(size=N))
    h = 21.0 * rng.uniform(size=N)
    P = np.zeros((N, D_AMBIENT))
    P[:, 0] = t * np.cos(t)
    P[:, 1] = h
    P[:, 2] = t * np.sin(t)

    Q = random_rotation(D_AMBIENT, rng)
    X = P @ Q.T
    x_min = X.min(axis=0)
    scale = (X.max(axis=0) - x_min).max()
    X = (X - x_min) / scale
    P = P / scale

    header = ",".join(f"x{k + 1}" for k in range(D_AMBIENT))
    np.savetxt(os.path.join(HERE, "swissroll_10d.csv"), X, delimiter=",", header=header, comments="", fmt="%.10g")

    # verifications
    assert np.allclose(Q.T @ Q, np.eye(D_AMBIENT))
    i, j = rng.integers(N, size=(2, 1000))
    assert np.allclose(np.linalg.norm(X[i] - X[j], axis=1), np.linalg.norm(P[i] - P[j], axis=1))
    print(f"{N} points, dimension {D_AMBIENT}")
    print(f"facteur d'echelle s = {scale:.4f}")
    print("min par coordonnee :", np.round(X.min(axis=0), 3))
    print("max par coordonnee :", np.round(X.max(axis=0), 3))
    print("ecart-type par coordonnee :", np.round(X.std(axis=0), 2))
    ev = np.linalg.eigvalsh(np.cov(X.T))[::-1]
    print("ACP, variance expliquee cumulee :", np.round(np.cumsum(ev) / ev.sum(), 3))


if __name__ == "__main__":
    main()
