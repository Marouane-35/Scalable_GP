# HODLR_enhanced_V01 : ce qui a changé par rapport à HODLRlib, et pourquoi

Base : HODLRlib (github.com/SAFRAN-LAB/HODLR), commit `9bf03b7`, licence MPL-2.0. Les changements sont
visibles par `git diff` (dépôt d'origine en remote `upstream`) ; les fichiers modifiés ou ajoutés sont
marqués `[HODLR_enhanced]` dans le code.

## 1. Pourquoi modifier HODLRlib

Pour un processus gaussien sur des données réelles en dimension d > 3, il faut quatre choses que HODLRlib ne
fournissait pas.

1. **Une erreur de compression contrôlée.**
   - L'ACA de HODLRlib (*rook pivoting*) s'arrête sur une *estimation* de l'erreur. Dans notre benchmark H²
     (expérience E), l'ACA manquait la précision demandée dans 150 blocs sur 240.
   - Le RRQR déjà présent dans HODLRlib (`"RRQR"`, `ColPivHouseholderQR::setThreshold` d'Eigen) coupe sur la
     taille des pivots, ce qui ne garantit pas ‖A − Ã‖ ≤ tol. Il construit aussi le bloc entier.
2. **Un bon ordre des points.**
   - Le KD-tree d'origine trie par **valeur absolue** de la coordonnée (`fabs` dans `mergeSortedLists`) : sur
     des données centrées-réduites, x et −x tombent dans la même moitié.
   - Il prend la coordonnée (niveau mod d), donc en d = 30 avec 8 niveaux, seules 8 coordonnées servent.
   - Dans notre benchmark (expérience C), l'arbre **2means** était 2 à 3 fois meilleur que les autres.
3. **Ce qu'il faut pour entraîner un GP** : la vraisemblance et son **gradient** par rapport aux
   hyperparamètres (l, f, s), ce qui demande aussi la matrice dK/dl, et la prédiction.
4. **Un usage depuis Python sans perte de vitesse.** L'interface Python d'origine appelle une fonction Python
   pour chaque coefficient de la matrice.

## 2. Les modifications, fichier par fichier

### Compression avec erreur contrôlée — `src/LowRank_RRQR.cpp` (nouveau), `LowRank.hpp/.cpp`

Chaque bloc hors diagonale A (m × n) est approché par une **décomposition interpolative** A ≈ L·A(I, :),
où les k lignes « squelettes » I sont choisies par une QR à pivot de colonnes (Householder) sur Cᵀ.

- **Critère d'arrêt.** La QR s'arrête au premier rang k où ‖R₂₂‖_F ≤ tol·‖C‖_F. Pour une QR à pivot,
  ‖R₂₂‖_F est **exactement** l'erreur de la décomposition sur C : la tolérance est donc une garantie, pas
  une estimation.
- **Erreur globale.** Si chaque bloc vérifie ‖A − Ã‖_F ≤ tol·‖A‖_F, alors toute la matrice vérifie
  ‖K − K̃‖_F ≤ tol·‖K‖_F.
- **Trois méthodes au choix**, via `method=` en Python :

| `method` | Principe | Garantie | Coût en évaluations du noyau |
|---|---|---|---|
| `rrqr` (défaut) | C = colonnes **échantillonnées**, puis vérification | statistique | ≈ (m + n)(2k + marge) quand le rang est petit devant le bloc |
| `rrqr_exact` | C = A entière | exacte | m·n par bloc |
| `aca` | rook pivoting d'origine | aucune | ≈ (m + n)k |

**Détail de `rrqr`.**

1. On évalue A sur 32 lignes au hasard, ce qui estime la norme de chaque colonne. Les colonnes sont ensuite
   tirées avec une probabilité proportionnelle à cette norme, car ce sont les colonnes des points proches
   de l'autre amas qui comptent.
2. QR sur l'échantillon. Si le rang dépasse la moitié de l'échantillon, on agrandit l'échantillon :
   sinon les lignes choisies collent aux colonnes tirées mais pas aux autres.
3. **Vérification** sur les colonnes non tirées : on calcule le résidu sur des lignes tirées avec une
   probabilité proportionnelle à leur norme (estimateur sans biais). Si l'erreur estimée dépasse tol,
   les colonnes au plus gros résidu entrent dans l'échantillon et on recommence.
4. Si l'échantillon couvre la moitié du bloc ou plus, on passe au bloc entier (exact), qui coûte alors moins
   cher.

C'est l'idée « échantillonner puis vérifier sur des points de contrôle » de la note de **Mohamed Chabani**
(20 octobre, sur les sample points de H2Pack), appliquée aux blocs HODLR.

**Pourquoi l'échantillonnage pondéré.** Une première version tirait colonnes et lignes de vérification
uniformément. En d = 2 avec un noyau très lisse, elle dépassait la tolérance (1,75 × tol à 1e-8, 3,2 × tol
à 1e-10), parce que l'erreur se concentre sur quelques colonnes que la vérification ne voyait pas. Avec le
tirage pondéré, l'erreur mesurée contre le dense reste entre 0,5 et 0,8 × tol sur tous les cas testés.

### Ordre des points — `src/Ordering.cpp` (nouveau)

HODLR coupe chaque nœud en deux moitiés d'indices, sur un nombre fixe de niveaux : la qualité de la
compression ne dépend donc que de **l'ordre** des points. Chaque nœud est coupé à la **médiane** d'une
projection, ce qui respecte exactement ce découpage en moitiés :

| `tree` | Direction de projection |
|---|---|
| `kd` | axe de plus grande variance |
| `pca` | premier axe principal |
| `2means` (défaut) | c₂ − c₁, où c₁ et c₂ sont les centres trouvés par 2-means (coupe à la médiane le long de cette direction : ce n'est pas le 2means de H2Pack, qui fait des amas de tailles inégales) |
| `kd_hodlrlib` | ordre d'origine, gardé pour comparaison |

Mesure de l'autotest (N = 3000, d = 6, tol 1e-6, mémoire en % du dense) :

| Ordre | `2means` | `pca` | `kd` | `kd_hodlrlib` | sans ordre |
|---|---|---|---|---|---|
| Mémoire | 77,2 % | 77,4 % | 77,6 % | 83,5 % | 92,6 % |

### Interface GP — `include/GP_HODLR.hpp`, `src/GP_HODLR.cpp` (nouveaux)

- **Noyaux.** K = f²·k(r; l) + s·I, avec k gaussien, Matérn 3/2 ou Matérn 5/2, et dK/dl, tous calculés
  en C++.
- **Perte.** L = ½ (yᵀα + log det K + N log 2π), avec α = K⁻¹y. Elle est **exacte** pour la matrice
  compressée : HODLR factorise K directement, il n'y a donc ni gradient conjugué ni SLQ comme dans HiGP.
- **Gradient.** ∂L/∂θ = ½ (tr(K⁻¹ ∂K/∂θ) − αᵀ (∂K/∂θ) α).
  - Les termes en α sont exacts.
  - Pour f et s, on utilise ∂K/∂f = (2/f)(K − sI) et ∂K/∂s = I : il ne faut que tr(K⁻¹).
  - Pour l, il faut une **seconde matrice HODLR**, dK/dl, construite sur le même arbre.
  - Les traces sont estimées par la méthode de **Hutchinson** (32 vecteurs ±1 par défaut, une seule
    résolution multiple), ou calculées exactement pour les tests (`exact_trace=True`).
- **Prédiction.** Moyenne et variance a posteriori, calculées par blocs de 256 points test.
- **Ordre des vecteurs.** Tous les vecteurs sont dans l'ordre d'origine des points ; la permutation de
  l'arbre est interne.

### Corrections dans le cœur de HODLRlib

- **`HODLR_SPD.cpp`.** Les deux factorisations de Cholesky n'étaient pas vérifiées : une matrice compressée
  non définie positive donnait des NaN sans prévenir. Elle lève maintenant une erreur claire, qui indique le
  niveau et le remède (baisser tol ou augmenter s).
- **`HODLR.cpp`.**
  - Le nombre de niveaux est calculé en entiers, au lieu de `log(N/M)/log(2)`, sensible aux arrondis.
  - Sur les premiers niveaux, qui ont moins de nœuds que de threads, les nœuds sont construits l'un après
    l'autre pour que les boucles internes utilisent tous les threads. Avant, le plus gros bloc tournait sur
    un seul thread.
  - Ajout de statistiques : rangs par niveau, mémoire, évaluations du noyau, temps.
- **`HODLR_Matrix`.**
  - Compteur des évaluations du noyau, sûr entre threads.
  - Nouvelle fonction `getEntries(lignes, colonnes)`.
  - Suppression de la boucle OpenMP imbriquée de `getMatrix`.
- **`CMakeLists.txt`.**
  - Bibliothèque statique, autotest C++ et module Python (pybind11 installé par pip ou par apt).
  - Eigen fourni dans `third_party/`.
  - **Plus de `-ffast-math`** : ce drapeau casse les tests de NaN et le contrôle de l'erreur.

## 3. Ce qui a été mesuré

Machine Windows, 8 threads, MSYS2 g++ 16. Noyau gaussien, s = 1e-2. L'erreur est ‖K̃ − K‖_F / ‖K‖_F.

**Autotests contre le calcul dense** (37 vérifications en C++, 26 en Python), tous réussis :

| Cas | Tol | `rrqr` | `rrqr_exact` | `aca` |
|---|---|---|---|---|
| Échantillonnage actif, N = 6000, d = 2 | 1e-6 / 1e-8 / 1e-10 | 0,67 / 0,54 / 0,54 × tol | – | – |
| Échantillonnage actif, N = 6000, d = 3 | 1e-6 / 1e-8 / 1e-10 | 0,63 / 0,67 / 0,79 × tol | – | – |
| N = 3000, d = 6, 4 amas | 1e-4 | 0,85 × tol, 48 % du dense | 0,85 × tol, 48 % du dense | 0,18 × tol, 68 % du dense |

Sur ces mêmes autotests :

- Gradient avec traces exactes, contre la formule dense : écart relatif ≈ 1e-9 pour les trois noyaux.
- Gradient avec Hutchinson à 64 vecteurs : écart de 0,01 % à 2 %.
- solve et log det : exacts pour la matrice compressée (écart 1e-12).

**Temps de construction** (K et dK/dl, tol 1e-6) :

| Données | Méthode | Construction | Mémoire K + dK/dl | Erreur |
|---|---|---|---|---|
| Uniformes, d = 3, N = 20 000 | `rrqr` | 46 s | 217 + 258 Mo (dense : 3052 Mo) | 7,4e-7 ✔ |
| | `aca` | 17,5 s | 239 + 357 Mo | **1,3e-6 ✘** sur ce tirage (moyenne de 3 estimations sur 5000 lignes) ; 8,6e-7 ✔ sur un autre tirage |
| kin40k, d = 8, N = 10 000, l = 2, tol 1e-4 | `rrqr` | 79 s | 384 + 475 Mo (dense : 763 Mo) | 9,3e-5 ✔ |
| | `aca` | 241 s | – | **perte de la définie-positivité** |
| kin40k, tol 1e-3 | `rrqr` et `aca` | – | – | non défini positif (erreur levée) |
| kin40k, N = 20 000, tol 1e-4 | `rrqr` | 240 s pour K | – | non défini positif (erreur levée) |
| kin40k, N = 20 000, tol 1e-6 | `rrqr` | **984 s** | 2321 + 2622 Mo (dense : 3052 Mo) | 9,9e-7 ✔ ; rangs 6735 pour des blocs de 10 000 |

**Précision du GP selon tol** (`bench/accuracy_vs_tol.py`, N = 3000, d = 4, gaussien l = 0,5, méthode
`rrqr`, écart relatif au dense, traces exactes) :

| s | tol | perte | gradient (l, f, s) | moyenne prédite |
|---|---|---|---|---|
| 1e-2 | 1e-4 | 1e-5 | **0,4 à 7 (faux)** | 1e-1 |
| 1e-2 | 1e-6 | 3e-6 | 2e-5 à 1e-4 | 5e-5 |
| 1e-2 | 1e-8 | 1e-9 | 1e-8 à 2e-7 | 3e-7 |
| 1e-1 | 1e-4 | 1e-4 | 1e-4 à 5e-3 | 5e-4 |
| 1e-1 | 1e-6 | 4e-7 | 2e-7 à 6e-6 | 4e-6 |

- Le gradient est beaucoup plus sensible à la compression que la perte, parce qu'il passe par K⁻¹ deux fois.
- Avec un bruit s ≈ 1e-2, il faut **tol ≤ 1e-6** pour entraîner ; c'est la valeur par défaut.
- À tol 1e-4, `aca` paraît plus précise (gradient à 4e-3 près), parce qu'elle dépasse la précision demandée,
  avec 50 % de mémoire en plus. Ce n'est pas garanti.

**Entraînement complet** (`python/example/train_gp.py`, 4800 points, d = 4, 30 pas d'Adam) :

- environ 3 à 7 s par pas ;
- la perte décroît ;
- RMSE de test 0,051 pour un bruit de 0,05.

## 4. Limites (à connaître avant les simulations)

- **HODLR compresse mal en grande dimension.** Tous les blocs hors diagonale sont compressés, y compris ceux
  entre amas voisins (admissibilité faible).
  - Sur kin40k (d = 8, tol 1e-4), la matrice garde **50 % de la mémoire du dense**, avec des rangs jusqu'à
    2000 pour des blocs de 5000.
  - Le H² du benchmark (admissibilité kNN) descendait à 17 % sur les mêmes données.
  - En d = 8, presque tous les blocs passent en mode exact, donc le coût reste en O(N²) évaluations.
  - À N = 20 000 et tol 1e-6 (la tolérance nécessaire pour un gradient juste), une construction prend
    16 min et garde 76 % de la mémoire du dense. Entraîner sur kin40k complet n'est donc pas réaliste avec
    HODLR. C'est le point à comparer avec H² dans le rapport.
  - Amélioration possible, non faite : stocker un bloc en dense quand son rang dépasse m·n/(m + n), ce qui
    coûte alors moins de mémoire que U et V.
- **Effet du `fabs` d'origine.** Il n'a pas été mesuré sur des données centrées : les points des autotests
  sont dans [0,1]^d, où `kd_hodlrlib` ne perd que 6 points (83,5 % contre 77,2 %). On s'attend à un écart
  plus grand sur des données centrées-réduites.
- **La garantie de `rrqr` est statistique.** Elle a été vérifiée contre le dense sur tous les cas testés,
  mais ce n'est pas une borne. `rrqr_exact` donne la borne exacte, pour un N moyen.
- **`rrqr` est 2 à 3 fois plus lent que `aca` quand l'ACA marche** (d = 3). En échange, l'erreur est
  respectée et la mémoire est 20 % plus faible. En d = 8, `rrqr` est plus rapide.
- **Tolérance et bruit.**
  - Avec un petit s, une tolérance trop lâche fait perdre la définie-positivité : il faut baisser tol ou
    augmenter s. Sur kin40k avec s = 1e-2, il fallait tol ≤ 1e-4.
  - Bien avant cette limite, le gradient devient faux (tableau ci-dessus) : avec s ≈ 1e-2, utiliser
    tol ≤ 1e-6.
  - `train_gp.py` réessaie avec tol/10 quand la définie-positivité est perdue, car s diminue pendant
    l'entraînement.
- **Coût de l'entraînement.** Chaque pas d'Adam reconstruit K et dK/dl, car l change (HiGP fait de même avec
  ses matrices H²). La factorisation coûte peu ; c'est la construction qui domine.
- **Bruit du gradient.** Les traces de Hutchinson rendent le gradient bruité (quelques % à 32 vecteurs). La
  perte, elle, est exacte.
- **Non testé ici.**
  - La compilation sous Linux n'a pas pu être lancée. La compilation CMake complète (bibliothèque, autotest,
    module Python) a été testée sous Windows avec MinGW.
  - La convention du noyau (k = exp(−r²/2l²)) est à comparer avec celle de HiGP.
