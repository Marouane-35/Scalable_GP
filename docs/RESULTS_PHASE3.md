# Phase 3 — Neighbor-based admissibility and fallback in H2Pack (C)

*28 November 2026. Code: `H2Pack-master/` (Mohamed's H2Pack + phases 2 and 3), full patch
`patch_phase2_phase3.diff` (4 files, applies cleanly to the original; built and tested on Windows only).
Benchmark: `bench_phase3.py` → `results/phase3.jsonl` (84 runs, no failures); figures: `plot_phase3.py` → `figures/`.*

## 1. What was added to H2Pack

| change | file | how to enable |
|---|---|---|
| **kNN admissibility** (inspired by ASKIT / GOFMM, not a re-implementation): exact graph of the k nearest neighbors (brute force, OpenMP); a node pair is *near* if more than θ % of the points of one node have a neighbor in the other, otherwise *admissible*. Replaces the ball test for the pca / apd / 2means trees. | `H2Pack_partition.c` | `H2P_ADM_KNN=32` (θ: `H2P_ADM_KNN_THR`, default 30) |
| **Fallback**: a basis still above tolerance after the 8 verification rounds is recomputed on its whole true far field (at most 8,000 points, regular stride). | `H2Pack_build_with_sample_point.c` | on by default (`H2P_SAMPLE_FALLBACK=0` to disable) |
| (from phase 2) FPS + per-basis verification, per-basis tolerance factor | `H2Pack_build_with_sample_point.c` | on by default; `H2P_SAMPLE_TOL_FACTOR` (default 20 %) |

**Checks.** With the options off, results are identical to phase 2 (box tree identical to the original). On CASP
(N = 20,000, kNN), the fallback is what keeps the error bounded: without it 28 bases fail and the error is
1.4·10⁻²; with it, 3·10⁻⁴.

## 2. Protocol

Gaussian kernel exp(−l r²) with l = 2/d (Mohamed's protocol), 2means tree, leaves ≤ 400 points, `JIT_mode=1`,
8 OpenMP threads, tolerance 10⁻⁴ (and 10⁻⁶ at N = 20,000). Error of the product on 2,000 rows against the exact
product (`direct_matvec`); memory U + B + D (the size B and D would have if stored); matvec time = median of 5;
dense product time estimated from `direct_matvec` on 2,000 rows × N/2,000. Dense matrix memory = N(N+1)/2 × 8 bytes
(9,537 MB at N = 50,000). Settings compared: geometric α = 1, geometric α = 0.5, kNN θ = 30 % (bases at 20 %),
kNN θ = 30 % with bases at 5 % of the tolerance.

## 3. Results at N = 50,000, tolerance 10⁻⁴

![](figures/phase3_N50000_tol1e-4.png)

Memory (MB), achieved error / tolerance, matvec time — dense: 9,537 MB (CASP: 7,377 MB) and 3–5 s per product:

| data | geometric α = 1 | geometric α = 0.5 | **kNN θ = 30 %** | kNN, bases 5 % |
|---|---|---|---|---|
| uniform 5D | 4,470 · 0.33 · 624 ms | 410 · 0.67 · 56 ms | **305 · 0.92 · 42 ms** | 325 · 0.21 · 45 ms |
| uniform 10D | 9,596 (all dense) · 1,487 ms | 6,057 · 0.09 · 957 ms | **1,209 · 0.24 · 160 ms** | 2,070 · 0.06 · 291 ms |
| uniform 20D | 9,595 (all dense) · 1,815 ms | 9,595 (all dense) | 9,782 · 0.10 · 1,710 ms | 10,831 · 0.02 |
| curved (m=2) 20D | 578 · 0.35 · 114 ms | 148 · 0.31 · 30 ms | **115 · 0.28 · 27 ms** | 116 · 0.07 · 26 ms |
| swissroll 10D | 364 · 0.08 · 58 ms | 112 · 0.15 · 19 ms | **108 · 0.12 · 18 ms** | 109 · 0.03 · 20 ms |
| swissroll 20D | 364 · 0.21 · 70 ms | 113 · 0.23 · 22 ms | **105 · 0.32 · 23 ms** | 106 · 0.09 · 24 ms |
| CASP 9D (N = 43,974) | 4,773 · 0.08 · 717 ms | 2,007 · 0.28 · 282 ms | 741 · **1.57** · 84 ms | 1,005 · **1.18** · 119 ms |

1. **Low intrinsic dimension (manifolds, swissroll)**: kNN and geometric α = 0.5 are equivalent (105–148 MB),
   3 to 5 × less than α = 1, **65 to 90 × less than the dense matrix**, with a product **150 to 200 × faster than
   the dense product** (e.g. curved 20D: 27 ms against ~4.7 s). Tolerance met everywhere.
2. **Moderate intrinsic dimension — this is where kNN pays off**:
   - uniform 5D: kNN 305 MB vs 410 (α = 0.5) vs 4,470 (α = 1);
   - **uniform 10D: kNN 1,209 MB (8 × less than dense, product 21 × faster), where α = 1 keeps everything dense
     and α = 0.5 still needs 6,057 MB.**
3. **CASP**: kNN reaches 741–1,005 MB (2–2.7 × less than α = 0.5, 5–6 × less than α = 1) and a product 30 × faster
   than dense, **but slightly above tolerance** (1.2–1.6 ×) and with long builds (134–185 s, see §5).
4. **Uniform 20D: nothing beats dense.** kNN finds admissible pairs, but their ranks are so high that the total
   exceeds the dense matrix, after a ~1,000 s build. This is the wall already seen in phases 1 and 2.

## 4. Higher accuracy (N = 20,000, tolerance 10⁻⁶)

![](figures/phase3_N20000_tol1e-6.png)

- Manifolds, swissroll, uniform 5D: same picture as at 10⁻⁴; kNN with bases at 5 % meets the tolerance everywhere
  (kNN at 20 %: uniform 5D at 2.0 ×).
- **CASP at 10⁻⁶: kNN fails** (27 × the tolerance at 20 %, 13 × at 5 %, despite 34–40 fallbacks), while geometric
  α = 0.5 meets it (0.38 ×, 1,241 MB). The kNN rule makes pairs admissible that are close in space; at high accuracy
  their bases need ranks the sampling and the 8,000-point fallback cannot provide.
- Uniform 10D at 10⁻⁶: kNN no longer beats dense (1,633 MB vs 1,526 MB).

## 5. Build time

- Manifolds and uniform up to 10D: kNN builds in 1–21 s at N = 50,000 (graph < 1 s at N = 20,000).
- CASP with kNN: 134–185 s at N = 43,974 (the fallback runs on 32–48 nodes, each an ID on up to 8,000 far points).
- Uniform 20D with kNN: ~1,000 s (huge ranks, for no gain).
- Unexplained outliers, not investigated: geometric α = 1 takes 135 s (curved 20D) and 217 s (swissroll 20D) at
  N = 50,000, against 2–9 s for the other settings on the same data.

## 6. Recommendations

| data | setting |
|---|---|
| low intrinsic dimension, any ambient dimension | 2means, **geometric α = 0.5** or **kNN θ = 30 %**, FPS + verification (default 20 %) |
| moderate intrinsic dimension (uniform 5–10D type) | 2means + **kNN θ = 30 %** — the only setting that compresses uniform 10D |
| real data like CASP, tolerance ~10⁻⁴ | kNN θ = 30 % with bases at 5 % (`H2P_SAMPLE_TOL_FACTOR=5`) — 2.7 × less memory than α = 0.5, but ~1.2 × the tolerance and slow build; α = 0.5 if the tolerance must be guaranteed |
| real data like CASP, tolerance ≤ 10⁻⁶ | **geometric α = 0.5** (kNN fails) |
| intrinsic dimension ≥ ~15–20 | H² does not help: use KeOps (exact product on GPU), Nyström, or additive kernels |
| always | keep the fallback on; never α = 0.1 |

## 7. Limitations

- Gaussian kernel only, with l = 2/d, which is smooth and flatters the manifolds (phase 1, §3.1); Matérn not measured.
- kNN tested with k = 32 and θ = 30 % only (θ chosen from the Python prototype, phase 2).
- The kNN graph is brute force, O(N² d): fine at 50,000 points (a few seconds), not at 10⁶ — an approximate
  nearest-neighbor search would be needed.
- One Windows machine, 8 threads; the patch is not yet compiled on Linux.
- The geometric α = 1 build-time outliers (§5) are not explained.

## 8. Possible next steps

1. Make the per-basis tolerance adaptive (stricter only for nodes whose admissible pairs are close), to fix CASP
   with kNN without paying 5 % everywhere.
2. Approximate nearest neighbors for the kNN graph, then test N = 10⁵–10⁶.
3. Matérn 3/2 and 5/2 kernels, HEPMASS (27D), and a comparison with KeOps for high intrinsic dimension.
