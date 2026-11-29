# H2Pack de Mohamed : portage Windows et nouvelle méthode des sample points (phase 2)

Point de départ : `H2Pack-master/` du dépôt
[MohamedChabani117/Hmatrix-for-gaussian-processes](https://github.com/MohamedChabani117/Hmatrix-for-gaussian-processes)
(commit `ca7c8d4`). Le diff complet est dans `patch_fps_verification.diff` (3 fichiers).

## Ce qui a changé

| fichier | changement |
|---|---|
| `src/H2Pack_build_with_sample_point.c` | **FPS** (`H2P_fps_select`) à la place de la grille d'ancres, même nombre de points ; **vérification de chaque base** sur 100 points du vrai champ lointain (ajout des 50 pires, coupe × 0,3, au plus 8 fois) ; facteur de tolérance par base `H2P_SAMPLE_TOL_FACTOR` (20 % par défaut) à la place du facteur 10⁻² |
| `src/utils.c`, `src/utils.h` | portage Windows : `drand48` / `srand48` / `lrand48` (même générateur 48 bits que POSIX), `_aligned_malloc` à la place de `posix_memalign` |

Les modifications ne touchent que les arbres `pca`, `apd`, `2means` ; l'arbre `box` (points proxy ou sample
points) est inchangé (vérifié : même erreur et même mémoire qu'avant).

## Phase 3 : admissibilité par voisins et repli

| fichier | changement |
|---|---|
| `src/H2Pack_partition.c` | **admissibilité kNN** (inspirée d'ASKIT / GOFMM) : graphe exact des k plus proches voisins (force brute, OpenMP) ; une paire de nœuds est proche si plus de θ % des points de l'un ont un voisin dans l'autre, sinon admissible ; remplace le test par boules quand `H2P_ADM_KNN > 0` (arbres pca / apd / 2means) |
| `src/H2Pack_build_with_sample_point.c` | **repli** : une base encore au-dessus de la tolérance après 8 tours est recalculée sur tout son vrai champ lointain (au plus 8 000 points pris à pas régulier) |

Patch complet (phases 2 et 3, 4 fichiers) : `patch_phase2_phase3.diff` (s'applique proprement sur le H2Pack
d'origine du dépôt, compilé et testé sous Windows seulement).

## Variables d'environnement

| variable | défaut | effet |
|---|---|---|
| `H2P_SAMPLE_FPS` | 1 | 0 : grille d'ancres d'origine |
| `H2P_SAMPLE_VERIF` | 1 | 0 : pas de vérification, facteur 10⁻² d'origine |
| `H2P_SAMPLE_TOL_FACTOR` | 20 | tolérance de chaque base en % de `rel_tol` (100 = note du 20 octobre ; 5 recommandé avec kNN sur des données difficiles comme CASP) |
| `H2P_SAMPLE_FALLBACK` | 1 | 0 : pas de repli sur tout le champ lointain |
| `H2P_ADM_KNN` | 0 | k > 0 : admissibilité par voisins avec k voisins (32 dans nos tests) |
| `H2P_ADM_KNN_THR` | 30 | seuil θ en % |
| `H2P_SAMPLE_VERBOSE` | absent | affiche le bilan de la vérification et du graphe kNN |

`H2P_SAMPLE_FPS=0 H2P_SAMPLE_VERIF=0` redonne exactement la méthode d'origine.

## Compiler sous Windows (MSYS2 ucrt64)

Paquets : `mingw-w64-ucrt-x86_64-gcc`, `mingw-w64-ucrt-x86_64-openblas`, `make`.

```bash
cd H2Pack-master/src
make -f GCC-OpenBLAS.make OPENBLAS_INSTALL_DIR=/ucrt64 INCS=-I/ucrt64/include/openblas libH2Pack.a -j8
cd ../pyh2pack
PY=/c/Users/<vous>/AppData/Local/Programs/Python/Python313
gcc -shared -O3 -std=gnu99 -fopenmp -march=native -DUSE_OPENBLAS -DMS_WIN64 -I../src -I$PY/Include \
    -I$PY/Lib/site-packages/numpy/_core/include -I/ucrt64/include/openblas pyh2pack.c ../src/libH2Pack.a \
    -L$PY/libs -lpython313 -lopenblas -lm -o pyh2pack.cp313-win_amd64.pyd
```

En Python, importer par `from pyh2pack_win import pyh2pack` (ajoute `C:\msys64\ucrt64\bin` au chemin des DLL).
Le patch s'applique proprement sur le H2Pack d'origine du dépôt (`git apply --check` vérifié). Les ajouts
Windows sont dans des `#ifdef _WIN32` ; **la compilation n'a été testée que sous Windows** (pas de machine Linux
ici) : à recompiler et relancer `test_port.py` sous Linux avant de l'adopter.

## Résultats (`test_port.py`, `results/port.jsonl`)

Noyau gaussien l = 2/d, N = 20 000, `JIT_mode=1`. Rapport erreur du produit / tolérance (≤ 1 = tolérance tenue) :

| cas | tol | origine | nouvelle (100 %) | **nouvelle (20 %, défaut)** |
|---|---|---|---|---|
| uniforme 3D, 2means, α = 1 | 10⁻⁴ | 0,03 (U+B 9 Mo) | 3,4 (3 Mo) | **0,79 (5 Mo)** |
| uniforme 5D, 2means, α = 1 | 10⁻⁴ | 0,03 (45 Mo) | 2,6 (10 Mo) | **0,58 (18 Mo)** |
| swissroll 10D, α = 1 | 10⁻⁶ | 0,01 | 1,7 | **0,30** |
| CASP, pca, α = 1 | 10⁻⁴ | 3,0 (67 Mo) | 0,12 (29 Mo) | **0,02 (59 Mo)** |
| CASP, pca, α = 0,5 | 10⁻⁴ | **15,9** | 0,95 | **0,19** |
| CASP, pca, α = 0,1 | 10⁻⁴ | **3 850** (erreur 0,39) | 21 | 13 |

- La méthode d'origine **sur-livre** sur les données faciles (précision et rangs payés pour rien) et **échoue**
  sur CASP (erreur 0,39 à α = 0,1 : l'échec observé par Mohamed est reproduit).
- La nouvelle méthode à 100 % reproduit la note du 20 octobre (erreur jusqu'à 1,5–6 × la tolérance : chaque base
  tient la tolérance, mais le produit cumule les erreurs des niveaux). À 20 %, la tolérance est tenue partout
  sauf à α = 0,1, qui reste à éviter.
- **Coût de la vérification** : négligeable sur les données faciles (construction 0,1–2 s, comme l'origine), mais
  nettement plus long quand les bases sont de rang élevé : CASP α = 0,5, tol 10⁻⁶ : 9 s → 30 s ; CASP α = 0,1,
  tol 10⁻⁶ : 10 s → 118 s (reconstructions successives des bases).
- Dans tous ces cas, la partie **dense** (D) domine la mémoire (300 à 1 300 Mo contre quelques dizaines pour U+B) :
  le levier suivant est l'admissibilité, pas les bases.
