"""Noyaux, mêmes conventions que les noyaux *_ND de H2Pack (paramètre l) :

  gaussian   K = exp(-l r^2)
  matern32   K = (1 + sqrt(3) l r) exp(-sqrt(3) l r)
  matern52   K = (1 + sqrt(5) l r + 5/3 l^2 r^2) exp(-sqrt(5) l r)

Le protocole de référence (Mohamed) est gaussian avec l = 2 / d.
"""
import numpy as np
from scipy.spatial.distance import cdist


def block(X, Y, kind="gaussian", l=1.0):
    if kind == "gaussian":
        return np.exp(-l * cdist(X, Y, "sqeuclidean"))
    r = cdist(X, Y)
    if kind == "matern32":
        s = np.sqrt(3.0) * l * r
        return (1.0 + s) * np.exp(-s)
    if kind == "matern52":
        s = np.sqrt(5.0) * l * r
        return (1.0 + s + s * s / 3.0) * np.exp(-s)
    raise ValueError(kind)


class Kernel:
    """Accès aux lignes / colonnes / blocs d'une matrice K(X, Y), avec comptage des entrées évaluées."""

    def __init__(self, X, Y, kind="gaussian", l=1.0):
        self.X, self.Y, self.kind, self.l = X, Y, kind, l
        self.n_eval = 0

    @property
    def shape(self):
        return (len(self.X), len(self.Y))

    def row(self, i):
        self.n_eval += len(self.Y)
        return block(self.X[i:i + 1], self.Y, self.kind, self.l)[0]

    def col(self, j):
        self.n_eval += len(self.X)
        return block(self.X, self.Y[j:j + 1], self.kind, self.l)[:, 0]

    def full(self):
        self.n_eval += len(self.X) * len(self.Y)
        return block(self.X, self.Y, self.kind, self.l)
