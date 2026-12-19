# Polyhedral Loop Skewing & Wavefront Hyperplane Parallelization

Unimodular affine scheduling (`T(i, j) = i + j`, skewing matrix $S = \begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$, $\det(S) = 1$) to unlock $O(\min(M, N))$-way SIMD/GPU parallelism along anti-diagonals in loop-carried 2D and 3D recurrences (Smith-Waterman DP, 2D Gauss-Seidel 5-point PDE stencil, and 3D wavefront stencils) while preserving **bit-exact** (`max_diff == 0.0`) equivalence to strictly sequential execution.

## Core Mathematical Transformation
Given a 2D iteration domain with positive loop-carried dependences $(d_i, d_j) \in \{(1, 0), (0, 1), (1, 1)\}$:
- **Forward unimodular transform:** $(i, j) \mapsto (t, p) = (i + j, j)$
- **Exact integer inverse:** $(t, p) \mapsto (t - p, p)$ (since $\det(S) = 1$, no rational rounding or iteration-space holes occur)
- **Dependence legality:** For every dependence $(d_i, d_j)$ with $d_i, d_j \ge 0$ and $d_i + d_j > 0$:
  $$T(i + d_i, j + d_j) = (i + j) + (d_i + d_j) > T(i, j)$$
  Hence every dependence strictly crosses wavefront hyperplanes, guaranteeing **zero intra-wavefront data hazards**.
- **Critical-path collapse:** Sequential depth $M \cdot N$ collapses to $M + N - 1$ parallel wavefront steps, yielding theoretical parallelism $\frac{M N}{M + N - 1} > \frac{N}{2}$ for square $N \times N$ grids (`256.25x` at `512 x 512`).

## Formal Lean 4 Proofs (`proofs.lean`)
14 pure Lean 4 core (`Init`-only — zero `Mathlib`, zero `sorry`, zero custom `axiom`) theorems verified by `/home/spark/.elan/bin/lean proofs.lean`:
1. `skew_matrix_unimodular`: $\det(S) = 1$ and $\det(S^{-1}) = 1$.
2. `skew_unskew_left_inv`: $\text{unskew2D}(\text{skew2D}(i, j)) = (i, j)$.
3. `skew_unskew_right_inv`: $\text{skew2D}(\text{unskew2D}(t, p)) = (t, p)$.
4. `skew_injective`: injectivity of $(i, j) \mapsto (i + j, j)$.
5. `dep_legality_north`: strict legality for $(1, 0)$.
6. `dep_legality_west`: strict legality for $(0, 1)$.
7. `dep_legality_northwest`: strict legality for $(1, 1)$.
8. `dep_legality_general_positive`: strict legality for all $(d_i, d_j) \ge (0, 0)$ with $d_i + d_j > 0$.
9. `zero_intra_wavefront_hazards`: no two cells on the same wavefront $t$ can have a positive dependence edge between them.
10. `skew3D_bijective_and_legal`: 3D hyperplane skewing $(i, j, k) \mapsto (i + j + k, j, k)$ bijectivity and strict dependence legality.
11. `wavefront_depth_strictly_less_than_sequential`: $M + N - 1 < M \cdot N$ for $M, N \ge 2$.
12. `wavefront_square_speedup_exceeds_half_N`: $N(2N - 1) < 2N^2$ for $N \ge 2$ (speedup $> N/2$).
13. `wavefront_domain_bounds`: $i < M \land j < N \implies i + j < M + N - 1$.
14. `wavefront_width_bounded_by_min_MN`: active anti-diagonal width is bounded by $\min(M, N)$.

## Verified Benchmarks (`sim.py`, `512 x 512`)

| Workload (`512 x 512`) | Seq Depth | Wavefront Depth | Theoretical Parallelism | Seq Wall Time | Wavefront Wall Time | Packed / View Wall Time | Wall Speedup | Max Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Smith-Waterman DP** | 262,144 | 1,023 | **256.25x** | 62.01 ms | 51.25 ms (strided) | **22.00 ms** (packed) | **2.82x** (`2.33x` vs strided) | **0.0e+00** |
| **2D Gauss-Seidel 5-pt** | 260,100 | 1,019 | **255.25x** | 114.14 ms | **15.24 ms** (flat stride view) | — | **7.49x** | **0.0e+00** |

- **Dependence legality checker (`64 x 64`, `{(1,0), (0,1), (1,1)}`):** `12,033` edges checked, `0` hazards.
- **Broken naive inner-`j` parallel Gauss-Seidel (`128 x 128`):** `9.8820e-01` max error (see `graveyard.md`).

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
