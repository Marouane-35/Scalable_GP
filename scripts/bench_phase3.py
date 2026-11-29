"""Phase 3 — H2Pack (C) : admissibilité géométrique vs par voisins (kNN), avec FPS + vérification + repli.

Chaque mesure dans un sous-processus (variables d'environnement H2P_*). Erreur du produit sur 2000 lignes
(direct_matvec), mémoire U + B + D (Mo, tailles qu'auraient B et D s'ils étaient stockés), temps de
construction et de produit (médiane de 5), temps du produit dense estimé (direct_matvec sur 2000 lignes x N/2000).
Sortie : results/phase3.jsonl (reprise possible).
Usage (depuis la racine du dépôt) : python scripts/bench_phase3.py [--N 20000 50000] [--only swissroll10 casp9]
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "phase3.jsonl")
PYH2 = os.path.join(ROOT, "H2Pack-master", "pyh2pack")
# nombre de threads OpenMP : variable OMP_NUM_THREADS si elle est définie, sinon tous les cœurs
THREADS = os.environ.get("OMP_NUM_THREADS") or str(os.cpu_count() or 4)

DATASETS = [("uniform", 5), ("uniform", 10), ("uniform", 20), ("curved2", 20), ("swissroll", 10),
            ("swissroll", 20), ("casp", 9)]
ADMS = {  # nom -> (alpha, variables d'environnement)
    "geom1":  (1.0, {}),
    "geom05": (0.5, {}),
    "knn30":  (1.0, {"H2P_ADM_KNN": "32", "H2P_ADM_KNN_THR": "30"}),
    "knn30f5": (1.0, {"H2P_ADM_KNN": "32", "H2P_ADM_KNN_THR": "30", "H2P_SAMPLE_TOL_FACTOR": "5"}),
}
TOLS = [1e-4, 1e-6]

WORKER = r"""
import sys, json, time, numpy as np
sys.path.insert(0, {root!r}); sys.path.insert(0, {pyh2!r})
import pyh2pack
from hmbench import data
nm, d, N, alpha, tol, tree = {args!r}
X = data.make(nm, N, d)
x = np.random.default_rng([d, 7]).standard_normal(N)
t0 = time.perf_counter()
A = pyh2pack.H2Mat(kernel="Gaussian_ND", krnl_dim=1, pt_coord=np.ascontiguousarray(X.T), pt_dim=d, JIT_mode=1,
                   rel_tol=tol, krnl_param=np.array([2.0 / d]), sample_pt=1, tree=tree, adm_alpha=alpha)
tb = time.perf_counter() - t0
y = A.matvec(x)
ts = []
for _ in range(5):
    t1 = time.perf_counter(); A.matvec(x); ts.append(time.perf_counter() - t1)
t2 = time.perf_counter(); z = A.direct_matvec(x, 0, 1999); td = (time.perf_counter() - t2) * N / 2000
st = A.get_statistic()
rank = np.asarray(st["rank"]); rank = rank[rank > 0]
print("RESULT " + json.dumps(dict(err=float(np.linalg.norm(y[:2000] - z) / np.linalg.norm(z)), t_build=tb,
      t_matvec=float(np.median(ts)), t_dense_est=td, mb_U=st["size_U"] * 8 / 2**20, mb_B=st["size_B"] * 8 / 2**20,
      mb_D=st["size_D"] * 8 / 2**20, mb_dense=N * (N + 1) / 2 * 8 / 2**20,
      n_adm=int(st["n_r_adm_pair"]), n_inadm=int(st["n_r_inadm_pair"]),
      rank_median=float(np.median(rank)) if rank.size else 0.0, rank_max=int(rank.max()) if rank.size else 0)))
A.clean()
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=[20000])
    ap.add_argument("--adms", nargs="+", default=list(ADMS))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--tols", type=float, nargs="+", default=TOLS)
    ap.add_argument("--tree", default="2means")
    args = ap.parse_args()
    done = set()
    if os.path.exists(OUT):
        done = {(r["data"], r["d"], r["N"], r["adm"], r["tol"], r["tree"]) for r in map(json.loads, open(OUT))}
    for N0 in args.N:
        for nm, d in DATASETS:
            if args.only and f"{nm}{d}" not in args.only:
                continue
            N = min(N0, 43974) if nm == "casp" else N0
            for adm in args.adms:
                alpha, env = ADMS[adm]
                for tol in args.tols:
                    key = (nm, d, N, adm, tol, args.tree)
                    if key in done:
                        continue
                    e = dict(os.environ, OMP_NUM_THREADS=THREADS, H2P_SAMPLE_VERBOSE="1", **env)
                    code = WORKER.format(root=ROOT, pyh2=PYH2, args=(nm, d, N, alpha, tol, args.tree))
                    try:
                        p = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, timeout=5400)
                        out = p.stdout + p.stderr
                    except subprocess.TimeoutExpired:
                        out = "TIMEOUT"
                    line = next((l for l in out.splitlines() if l.startswith("RESULT ")), None)
                    info = [l.split(": ", 1)[-1].strip() for l in out.splitlines() if "verification" in l or "kNN admissibility" in l]
                    rec = {"data": nm, "d": d, "N": N, "adm": adm, "alpha": alpha, "tol": tol, "tree": args.tree, "info": info}
                    if line is None:
                        rec["error"] = out[-600:]
                    else:
                        rec.update(json.loads(line[7:]))
                    with open(OUT, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    if "err" in rec:
                        tot = rec["mb_U"] + rec["mb_B"] + rec["mb_D"]
                        print(f"{nm:9s}{d:3d} N={N:6d} {adm:6s} tol={tol:.0e}: err {rec['err']:.1e} ({rec['err'] / tol:.2f}x) "
                              f"mem {tot:7.0f}/{rec['mb_dense']:.0f} Mo (D {rec['mb_D']:.0f}) rang {rec['rank_median']:.0f}/{rec['rank_max']} "
                              f"build {rec['t_build']:6.1f}s mv {1000 * rec['t_matvec']:7.1f}ms (dense ~{rec['t_dense_est']:.2f}s) "
                              f"| {' ; '.join(info)}", flush=True)
                    else:
                        print(f"{nm} d={d} N={N} {adm} tol={tol}: ERREUR {rec['error'][-300:]}", flush=True)


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    main()
