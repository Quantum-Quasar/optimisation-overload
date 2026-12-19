# `equivariant-gnn-spherical-harmonics-opt` (`GauntSO2-EquivGNN`)

Replacing naive `O(L^6)` dense Clebsch-Gordan tensor products with **SO(2) edge-aligned, Gaunt-sparse `O(L^3)` tensor products** while preserving **exact SO(3) rotational equivariance** (`< 1e-12` error across `L = 1..6`).

## Formal Lean 4 Proof Corpus (`proofs.lean`)

**11 theorems** machine-checked in pure Lean 4 `Init` (zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `irrep_dim_sum_eq_sq` — Induction proof that `∑_{l=0}^L (2l + 1) = (L + 1)^2`.
2. `dense_cg_ops_eq_pow6` — Naive dense CG contraction scales as `(L + 1)^6`.
3. `triangle_rule_sparsity_bound` — Valid `l3` count `2 * min(l1, l2) + 1 ≤ 2 * L + 1`.
4. `gaunt_parity_strictly_reduces` — Gaunt parity (`l1 + l2 + l3` even) strictly reduces valid couplings for `l1, l2 ≥ 1`.
5. `so2_m_conservation_exact` — With `m2 = 0` on the z-aligned edge, `m1 + m2 = m3 ↔ m1 = m3`.
6. `so2_reduced_ops_le_cubic` — SO(2) edge-aligned ops bounded by `2 * (L + 1)^3`.
7. `wigner_d_rot_ops_le_cubic` — Block-diagonal Wigner-D rotation cost `∑ (2l+1)^2 ≤ (2L+1)(L+1)^2`.
8. `asymptotic_speedup_L6_beats_L3` — Strict dominance `so2ReducedOpsBound L < denseCGOps L` for all `L ≥ 1`.
9. `concrete_speedup_L6_gt_184x` — At `L = 6`, `denseCGOps 6 = 117,649` vs `so2ReducedOpsBound 6 = 637` (`> 184x`).
10. `equivariance_composition` — Group-action equivariance is closed under layer composition `g ∘ f`.
11. `truncating_m_drops_modes` — Truncating `|m| > m_max < L` drops `2 * (L - m_max) > 0` irrep modes.

## Verified Metrics (`sim.py` / `verify.py`, seed `20261218`)

Exact Wigner-D matrices, Racah Clebsch-Gordan coefficients, and spherical harmonics in FP64 NumPy:

| Degree `L` | Irrep Dim `(L+1)^2` | Dense CG MACs | Sparse CG MACs | GauntSO2 Total MACs | FLOP Speedup | Dense (us) | SO(2) (us) | Wall Speedup | Dense Parity Err | SO(3) Equiv Err |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 64 | 10 | 26 | 2.5x | 1.9 | 70.1 | 0.03x | 1.14e-16 | 1.42e-16 |
| 2 | 9 | 729 | 71 | 89 | 8.2x | 4.4 | 124.3 | 0.04x | 2.29e-16 | 4.71e-16 |
| 3 | 16 | 4,096 | 269 | 212 | 19.3x | 138.7 | 111.2 | 1.25x | 5.55e-16 | 7.02e-16 |
| 4 | 25 | 15,625 | 804 | 415 | 37.7x | 790.7 | 145.6 | 5.43x | 5.55e-16 | 9.07e-16 |
| 5 | 36 | 46,656 | 1,935 | 718 | 65.0x | 1139.4 | 201.3 | 5.66x | 1.12e-15 | 1.41e-15 |
| **6** | **49** | **117,649** | **4,138** | **1,141** | **103.1x** | **2083.2** | **173.3** | **12.02x** | **1.01e-15** | **1.59e-15** |

See `graveyard.md` for 4 quantitatively verified failure modes (Dense CG `117,649`-MAC explosion at `L=6`, high-`m` truncation `66.1%` relative error, missing inverse Wigner-D rotation `1.595` equivariance violation, and `L=1` rotation overhead).

## Reproduction

```bash
/home/spark/.elan/bin/lean equivariant-gnn-spherical-harmonics-opt/proofs.lean
python3 equivariant-gnn-spherical-harmonics-opt/verify.py
python3 -m pytest -q equivariant-gnn-spherical-harmonics-opt/test_gaunt_so2.py
```
