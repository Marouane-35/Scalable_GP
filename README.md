# h2pack-gp — matrices H² en grande dimension pour les processus gaussiens

Version modifiée de [H2Pack](https://github.com/scalable-matrix/H2Pack) (licence MIT, voir
`H2Pack-master/LICENSE`) pour compresser des matrices de noyau K(X, X) quand la dimension d dépasse 3,
avec une interface Python simple (`h2pack_gp.py`), un notebook de démo et les scripts de benchmark du projet
(Pôle Projet « Scalable GP's », S7).

## Ce qui a été modifié dans H2Pack

| Ajout | Fichier C | Auteur |
|---|---|---|
| Arbres `pca`, `apd`, `2means` et admissibilité par boules (paramètre `adm_alpha`) | `H2Pack_partition.c` | Mohamed Chabani |
| Sample points choisis par FPS (au lieu de la grille d'ancres) | `H2Pack_build_with_sample_point.c` | phase 2 |
| Vérification de chaque base sur 100 points de contrôle, ajout de points si l'erreur dépasse la tolérance | idem | phase 2 |
| Tolérance de chaque base = 20 % de `tol` (les erreurs s'ajoutent d'un niveau à l'autre) | idem | phase 2 |
| Repli sur tout le champ lointain (≤ 8000 points) si la vérification échoue | idem | phase 3 |
| Admissibilité par plus proches voisins (kNN, k = 32, seuil 30 %) | `H2Pack_partition.c` | phase 3 |
| Compilation sous Windows (MSYS2) | `utils.c`, `utils.h` | phase 2 |

Le détail des changements est dans `docs/patch_phase2_phase3.diff` et les résultats dans
`docs/RESULTS_PHASE3.md`.

## Démarrer dans le navigateur (GitHub Codespaces, gratuit)

1. Sur la page GitHub du dépôt : bouton vert **Code** → onglet **Codespaces** → **Create codespace on main**.
2. Attendre la construction (5 à 10 min la première fois) : l'image Docker est construite puis
   `scripts/build.sh` compile H2Pack et pyh2pack et lance `scripts/check_install.py`, qui doit afficher
   `Installation OK`.
3. Ouvrir `notebooks/demo_h2pack.ipynb` et choisir le noyau Python `/opt/venv/bin/python`.

Offre gratuite : 120 heures-cœur par mois (60 h avec la machine à 2 cœurs) et 15 Go de stockage.
Penser à **arrêter le codespace** après usage (menu Codespaces → Stop) ; il s'arrête seul après 30 min
d'inactivité.

Après une modification du code C : `bash scripts/build.sh` dans le terminal.

Si la compilation échoue à la création, le codespace reste utilisable : relancer `bash scripts/build.sh`
dans le terminal pour voir l'erreur.

## Démarrer avec Docker sur sa machine

Avec Docker Desktop, depuis la racine du dépôt (PowerShell ou bash) :

```bash
docker build -t h2pack-gp .
```
```bash
docker run --rm -it -v "${PWD}:/work" h2pack-gp bash scripts/build.sh
```
```bash
docker run --rm -it -p 8888:8888 -v "${PWD}:/work" h2pack-gp jupyter lab --ip=0.0.0.0 --no-browser --allow-root
```

L'image ne contient que les outils (gcc, OpenBLAS, Python) ; la compilation se fait dans le dossier du dépôt.

## Utilisation

```python
import numpy as np, h2pack_gp
from hmbench import data

X = data.make("swissroll", 20000, 10)                 # (N, d)
A = h2pack_gp.build(X, kernel="Gaussian_ND", tol=1e-6, tree="2means", knn=32)
y = A.matvec(np.random.randn(len(X)))                 # produit K y
print(h2pack_gp.matvec_error(A), h2pack_gp.memory_mb(A))
f = h2pack_gp.sample_gaussian(A, rng=np.random.default_rng(0), nugget=1e-4)   # f ~ N(0, K + nugget I)
```

Options principales de `build` :

| Option | Défaut | Rôle |
|---|---|---|
| `kernel` | `"Gaussian_ND"` | aussi `Exponential_ND`, `Matern32_ND`, `Matern52_ND` |
| `l` | `2/d` | paramètre du noyau (convention H2Pack) |
| `tol` | `1e-6` | précision relative visée pour le produit |
| `tree` | `"2means"` | `pca`, `apd`, ou `box` (d ≤ 3 seulement, points proxy) |
| `adm_alpha` | `1.0` | admissibilité géométrique ; 0,5 compresse plus |
| `knn` | `0` | 32 = admissibilité kNN (données sur une variété) |
| `tol_factor` | `20` | tolérance de chaque base en % de `tol` ; 5 pour kNN sur données difficiles (CASP) |
| `fps`, `verif`, `fallback` | `True` | `False` pour les trois = méthode d'origine de H2Pack |

## Benchmarks

```bash
python scripts/bench_phase3.py --N 20000 --only swissroll10 casp9   # écrit results/phase3.jsonl
```

Résumé (N = 50 000, tol = 1e-4, noyau gaussien ; matrice dense = 9,5 Go) :

- données sur une variété (swissroll, courbe de dimension 2) : 105 à 148 Mo avec kNN ou α = 0,5,
  produit 150 à 200 fois plus rapide que le produit dense ;
- uniforme en dimension 10 : seule l'admissibilité kNN compresse (1,2 Go, 8 fois moins que dense) ;
- CASP (d = 9) : kNN donne 741 à 1005 Mo mais une erreur de 1,2 à 1,6 × tol ; à tol = 1e-6 préférer α = 0,5 ;
- uniforme en dimension 20 : aucune méthode ne bat la matrice dense.

C'est la dimension **intrinsèque** des données, pas d, qui décide si la compression marche.

## Structure

```
Dockerfile, .devcontainer/      image Linux (Ubuntu 24.04, gcc, OpenBLAS, Python) et config Codespaces
H2Pack-master/                  H2Pack modifié (src/ en C, pyh2pack/ interface Python)
h2pack_gp.py                    interface simple : build, matvec_error, memory_mb, sample_gaussian
hmbench/                        jeux de données (uniform, curved, swissroll, casp) et noyaux denses
data/                           CASP_9d.csv, générateur du swissroll
scripts/                        build.sh, check_install.py, bench_phase3.py
notebooks/demo_h2pack.ipynb     démo
docs/                           patch C, résultats de la phase 3, notes
```

## Crédits

H2Pack : H. Huang, X. Xing, E. Chow (Georgia Tech), licence MIT. Arbres et admissibilité en grande
dimension : Mohamed Chabani. Admissibilité kNN inspirée d'ASKIT (March, Xiao, Biros) et de GOFMM (Yu, Levitt, Reiz, Biros).
