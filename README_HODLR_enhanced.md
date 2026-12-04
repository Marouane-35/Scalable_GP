# HODLR_enhanced_V01

Version modifiée de **HODLRlib** (SAFRAN-LAB/HODLR, commit `9bf03b7`, licence MPL-2.0) pour les processus
gaussiens en grande dimension :

- **compression RRQR avec contrôle de l'erreur** : chaque bloc hors diagonale vérifie
  ‖A − Ã‖_F ≤ tol·‖A‖_F, donc ‖K − K̃‖_F ≤ tol·‖K‖_F pour toute la matrice. Deux variantes : `rrqr`
  (échantillonnée, avec vérification) et `rrqr_exact` (bloc entier, garantie exacte). L'ACA d'origine reste
  disponible (`aca`) ;
- **ordre des points** (`2means`, `pca`, `kd`) à la place du KD-tree d'origine, qui triait par valeur
  absolue et n'utilisait que les premières coordonnées ;
- **interface GP** : perte (vraisemblance), **gradients en (l, f, s)** pour entraîner les hyperparamètres,
  prédiction (moyenne et variance), noyaux gaussien, Matérn 3/2 et 5/2 ;
- **module Python** `hodlr_enhanced` (pybind11), noyau calculé en C++ avec OpenMP ;
- erreurs claires (matrice compressée non définie positive) au lieu de NaN silencieux, statistiques
  (rangs, mémoire, nombre d'évaluations du noyau).

Le détail des changements et leurs raisons est dans [NOTE_MODIFICATIONS.md](NOTE_MODIFICATIONS.md).

## Installation sous WSL / Ubuntu

```bash
sudo apt update
sudo apt install -y g++ cmake make python3 python3-dev python3-pip python3-venv
python3 -m venv ~/venv-hodlr && source ~/venv-hodlr/bin/activate
pip install numpy pybind11
cd HODLR_enhanced_V01
bash scripts/self_check.sh
```

`self_check.sh` compile la bibliothèque, puis lance les deux autotests (C++ puis Python). Il doit finir par
`OK: HODLR_enhanced works on this machine`. Le module Python est écrit dans `python/`
(`hodlr_enhanced.cpython-3xx-x86_64-linux-gnu.so`) :

```bash
export PYTHONPATH=$PWD/python:$PYTHONPATH
python3 -c "import hodlr_enhanced; print(hodlr_enhanced.__doc__)"
```

Eigen 3.4.0 est fourni dans `third_party/eigen` (en-têtes seulement), donc rien d'autre n'est à installer.
Avec Docker : `docker build -t hodlr-enhanced . && docker run --rm hodlr-enhanced`.

## Utilisation (Python)

```python
import numpy as np, hodlr_enhanced as he

gp = he.GP(X, leaf_size=256, tree="2means", seed=0)        # X : (N, d) ; l'arbre est construit une fois
gp.build("gaussian", l=0.8, f=1.0, s=1e-2, tol=1e-6, method="rrqr", with_grad=True)

L, dl, df, ds = gp.loss_grad(y, n_probes=32, seed=0)      # perte et gradient
mean, var = gp.predict(Xtest, y)                           # prédiction
```

| Fonction | Rôle |
|---|---|
| `GP(X, leaf_size=256, tree="2means", seed=0)` | ordonne les points (arbre) ; `tree` : `2means`, `pca`, `kd`, `kd_hodlrlib` (ordre d'origine), `none` |
| `build(kernel, l, f, s, tol, method, with_grad)` | construit et factorise K = f²·k(r; l) + s·I (et dK/dl si `with_grad`) |
| `loss(y)` | L = ½ (yᵀK⁻¹y + log det K + N log 2π), exacte pour la matrice compressée |
| `loss_grad(y, n_probes=32, seed=0, exact_trace=False)` | (L, ∂L/∂l, ∂L/∂f, ∂L/∂s) |
| `predict(Xs, y, return_var=True, include_noise=False)` | moyenne et variance a posteriori |
| `matvec(x)`, `matvec_dl(x)`, `solve(b)`, `logdet()` | produits K·x et (∂K/∂l)·x, K⁻¹b, log det K |
| `estimate_error(n_rows=1000)` | estimation de ‖K̃ − K‖_F / ‖K‖_F sur des lignes tirées au hasard |
| `stats(derivative=False)` | rangs par niveau, mémoire (Mo) contre dense, évaluations du noyau, temps |

Tous les vecteurs sont dans **l'ordre d'origine** des points (la permutation de l'arbre est appliquée en
interne).

Noyaux, avec r = ‖x − x'‖ : `gaussian` exp(−r²/(2l²)) ; `matern32` (1 + a)e^(−a), a = √3·r/l ;
`matern52` (1 + a + a²/3)e^(−a), a = √5·r/l. **Vérifier que c'est la même convention que HiGP** avant de
comparer des valeurs de l.

Le gradient est pris par rapport aux paramètres **bruts** (l, f, s). Pour optimiser θ avec
(l, f, s) = softplus(θ) comme HiGP, multiplier par sigmoid(θ) ; voir `python/example/train_gp.py`
(Adam, normalisation par N, prédiction et RMSE sur un jeu de test, lit un CSV dont la dernière colonne est
la cible).

## Choisir les réglages

- **`method`** :
  - `rrqr` (par défaut) : erreur contrôlée, avec une garantie statistique ;
  - `rrqr_exact` : garantie exacte, mais construit chaque bloc en entier (mémoire du plus gros bloc :
    (N/2)² × 8 octets × 2, donc à réserver à N ≤ 20 000 environ) ;
  - `aca` : l'ACA d'origine, la plus rapide à construire, mais sans garantie sur l'erreur et avec des rangs
    plus grands.

  Mesures sous Windows sur 8 threads :
  - kin40k (d = 8, N = 10 000, tol 1e-4) : `rrqr` met 79 s ; `aca` met 241 s **et perd la
    définie-positivité** ;
  - N = 20 000, d = 3, tol 1e-6 : `rrqr` met 46 s pour K et dK/dl, prend 475 Mo et respecte tol (7,4e-7).
    `aca` met 17,5 s et prend 596 Mo. Son erreur dépend des points : 8,6e-7 sur un tirage, 1,3e-6 (au-dessus
    de tol) sur un autre (moyenne de 3 estimations sur 5000 lignes).

  Voir NOTE_MODIFICATIONS.md.
- **Mémoire et temps de `rrqr` en grande dimension** : quand le rang d'un bloc approche la moitié de sa
  taille (le cas en d ≥ 8), `rrqr` traite le bloc entier, comme `rrqr_exact`. Le plus gros bloc demande alors
  environ 2·(N/2)²·8 octets : 1,6 Go à N = 20 000, 6,4 Go à N = 40 000. Le coût reste en O(N²) évaluations
  du noyau.
  - **Mesure sur kin40k (d = 8, N = 20 000, tol 1e-6)** : une construction de K et dK/dl prend **984 s**
    (16 min) et 2,3 + 2,6 Go, contre 3,05 Go pour le dense.
  - Les rangs atteignent 6735 pour des blocs de 10 000 : HODLR ne compresse presque plus.
  - À tol 1e-4, K n'est plus définie positive à N = 20 000.
  - Comme chaque pas d'Adam reconstruit les matrices, **entraîner sur kin40k complet avec HODLR n'est pas
    réaliste**. Il faut un sous-échantillon (N ≤ 10 000) ou un jeu de dimension intrinsèque plus faible.
- **`tol`** : erreur relative de chaque bloc. **Valeur conseillée : 1e-6** (la valeur par défaut). L'erreur
  sur la perte, le gradient et la prédiction est bien plus grande que tol quand le bruit s est petit
  (`bench/accuracy_vs_tol.py`, N = 3000, d = 4, gaussien l = 0,5, écart relatif au dense) :

  | s | tol | perte | gradient (l, f, s) | moyenne prédite |
  |---|---|---|---|---|
  | 1e-2 | 1e-4 | 1e-5 | **0,4 à 7 (faux)** | 1e-1 |
  | 1e-2 | 1e-6 | 3e-6 | 2e-5 à 1e-4 | 5e-5 |
  | 1e-2 | 1e-8 | 1e-9 | 1e-8 à 2e-7 | 3e-7 |
  | 1e-1 | 1e-4 | 1e-4 | 1e-4 à 5e-3 | 5e-4 |
  | 1e-1 | 1e-6 | 4e-7 | 2e-7 à 6e-6 | 4e-6 |

  Donc :
  - avec s ≈ 1e-2, tol 1e-4 donne une perte correcte mais un gradient faux ;
  - avec s ≥ 0,1, tol 1e-4 reste utilisable.

  À tol 1e-4, `aca` paraît plus précis que `rrqr` parce qu'elle va plus loin que la tolérance demandée,
  avec plus de mémoire. Elle ne le garantit pas.
- **Définie-positivité** : si s est trop petit pour la tolérance, la matrice compressée n'est plus définie
  positive et `build` lève `RuntimeError` (« not positive definite »). Il faut alors baisser `tol` ou
  augmenter s. `python/example/train_gp.py` le fait automatiquement : il réessaie avec tol/10, car s
  diminue pendant l'entraînement.
  - Condition suffisante (pessimiste) : tol < s / ‖K‖_F ≈ s / (f²·N).
  - En pratique, des tolérances bien plus lâches passent.
- **`n_probes`** : 32 probes Hutchinson donnent quelques % d'erreur sur les termes de trace du gradient,
  bruit acceptable pour Adam. La perte elle-même est exacte. `exact_trace=True` sert à tester sur un petit N.
- **`tree`** : `2means` par défaut. C'est une coupe à la médiane le long de la direction trouvée par 2-means,
  pas le 2means de H2Pack. Dans l'autotest, il fait jeu égal avec `pca` et `kd` (77,2 / 77,4 / 77,6 % du
  dense). `kd_hodlrlib` (ordre d'origine) et `none` ne servent qu'aux comparaisons.

## Scripts de mesure (`bench/`)

| Script | Mesure |
|---|---|
| `accuracy_vs_tol.py [N] [d]` | écart au dense de la perte, du gradient et de la prédiction selon tol, s et la méthode |
| `perf_kin40k.py kin40k.csv.gz [N] [tols] [méthodes]` | temps, mémoire et erreur sur kin40k (d = 8) |
| `perf_synthetic.py "[(N, d, l, méthodes)]"` | idem sur données uniformes |
| `error_check_20k.py` | erreur de `rrqr` et `aca` à N = 20 000 (5000 lignes, 3 tirages) |

## Ce qui a été vérifié

- Les autotests `tests/test_enhanced.cpp` (37 vérifications) et `python/test/test_enhanced.py` comparent tout
  au calcul dense :
  - erreur de compression ≤ tol pour `rrqr` et `rrqr_exact` (tol 1e-4 à 1e-10), y compris des cas où
    l'échantillonnage est vraiment utilisé ;
  - solve et log det exacts pour la matrice compressée ;
  - perte et gradient pour les trois noyaux (écart 1e-9 avec traces exactes) ;
  - prédiction ;
  - blocs de rang 0, N qui n'est pas une puissance de 2, et détection de la perte de définie-positivité.
- Tout passe sous Windows (MSYS2 g++ 16, Python 3.13).
- Sous Linux (GitHub Codespace, CMake + g++) : les 37 vérifications C++ et toutes les vérifications Python
  passent. `scripts/self_check.sh`
  vérifie d'abord que numpy, pybind11 et les en-têtes Python sont présents pour `python3`, et indique quoi
  installer sinon : c'est le premier test à lancer sous WSL.

## Licence

Les fichiers de HODLRlib et leurs modifications restent sous MPL-2.0 (voir `License.md`). Eigen est sous
MPL-2.0 (`third_party/eigen/COPYING.*`).
