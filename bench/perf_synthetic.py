"""Timing on uniform synthetic data (tol 1e-6): build time, memory, error, gradient time.

    python bench/perf_synthetic.py "[(20000, 3, 0.2, ('rrqr', 'aca'))]"      # list of (N, d, l, methods)
"""
import os, sys, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "build_win")]
if os.name == "nt":
    os.add_dll_directory(os.environ.get("MSYS_BIN", r"C:\msys64\ucrt64\bin"))
import hodlr_enhanced as he
rng = np.random.default_rng(0)
cases = [(10000, 3, 0.2, ("rrqr","rrqr_exact","aca"))]
if len(sys.argv) > 1: cases = eval(sys.argv[1])
for (N, d, l, methods) in cases:
    X = rng.uniform(size=(N, d)); y = np.sin(5*X[:,0]) + 0.1*rng.standard_normal(N)
    for m in methods:
        gp = he.GP(X, leaf_size=256)
        t = time.time(); gp.build("gaussian", l=l, f=1.0, s=1e-2, tol=1e-6, method=m, with_grad=True); tb = time.time()-t
        st = gp.stats(); sd = gp.stats(True); t = time.time(); r = gp.loss_grad(y, n_probes=32); tg = time.time()-t
        print(f"N={N} d={d} {m:10s} build {tb:6.1f}s (K {st['assemble_seconds']:.1f}s, dK {sd['assemble_seconds']:.1f}s, fact {gp.factorize_seconds:.1f}s) evals {st['n_evals']/N**2:4.2f}N^2 resamp {st['rrqr_resamples']}/{sd['rrqr_resamples']} vfail {st['rrqr_verify_fails']}/{sd['rrqr_verify_fails']} mem {st['memory_mb']:5.0f}+{sd['memory_mb']:.0f}/{st['dense_mb']:.0f}MB err {gp.estimate_error(500):.1e} grad {tg:.1f}s ranks {st['max_rank'][:3]}/{sd['max_rank'][:3]}", flush=True)
