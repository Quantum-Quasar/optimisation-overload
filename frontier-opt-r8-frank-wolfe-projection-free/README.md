# Projection-Free Frank-Wolfe & Away-Step Frank-Wolfe Optimization

Eliminates expensive `O(n^3)` full-SVD nuclear-norm projections (and `O(d log d)` simplex projections) via cheap `O(p n^2)` rank-1 power-iteration / `O(d)` argmin Linear Minimization Oracles (LMO), while maintaining:
- **Exact Feasibility:** Every iterate is a convex combination `(1 - γ) x + γ s` with zero projection step.
- **Certified Optimality:** Free observable duality gap `G(x) = ⟨∇f(x), x - s⟩ ≥ f(x) - f(x*)`.
- **Structured Sparsity / Low Rank:** `rank(X_k) ≤ k + 1` (each step adds at most one rank-1 atom).
- **Linear Convergence on Polytopes:** Away-Step Frank-Wolfe (AFW, Lacoste-Julien & Jaggi 2015) eliminates vanilla FW zigzagging via away and drop steps.

## Verified Benchmarks (`sim.py`)

### 1. Nuclear-Norm Matrix Completion (`||X||_* <= tau`, `r* = 5`, `25%` observed, `35` iterations)

| Dimension `n` | PGD-FullSVD (ms / iter) | FW-Rank1LMO (ms / iter) | Wall-Clock Speedup | FW Iterate Rank | FW Certified Gap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `128` | `152.24 ms/it` | `0.78 ms/it` | **`>40×`** | `35` (`≤ 36`) | `8.4686` (`≥ obj 2.2967`) |
| `256` | `123.34 ms/it` | `2.97 ms/it` | **`41.6×`** | `35` (`≤ 36`) | `19.1471` (`≥ obj 4.5356`) |

### 2. Simplex-Constrained Quadratic Minimization (`d = 200`, sparse active face `s* = 8`, `250` iterations)

| Method | Final Objective `f(x)` | Certified Gap `G(x)` | Support `nnz(x)` | Away / Drop Steps | Feasibility Err |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `PGD-Simplex` | `2.313e-10` | `2.839e-06` | `32` | `0 / 0` | `2.2e-16` |
| `Standard-FW` | `3.655e-04` | `1.454e-03` | `13` | `0 / 0` | `2.2e-16` |
| **`AwayStep-FW`** | **`2.122e-26`** | **`9.891e-14`** | **`8`** (exact) | **`52 / 3`** | **`0.0e+00`** |

## Lean 4 Formal Theorem Inventory (`proofs.lean` — Pure `Init`, 13 Theorems)

1. `convex_comb_nonneg` — Non-negativity preservation under scaled convex combination (`0 ≤ γ ≤ D`).
2. `convex_comb_bounds_preservation` — Interval/box feasibility preservation `[lo, hi]`.
3. `convex_comb_simplex_sum_preservation` — Exact linearity of `sumInt` under convex combination.
4. `simplex_feasibility_preserved` — Exact scaled simplex sum conservation (`sum = D → D * D`).
5. `lmo_minimality_bound` — LMO optimality `⟨g, s⟩ ≤ ⟨g, x*⟩ → ⟨g, x - x*⟩ ≤ ⟨g, x - s⟩`.
6. `fw_duality_gap_nonneg` — Non-negativity of the Frank-Wolfe duality gap `G(x) ≥ 0`.
7. `fw_duality_gap_certifies_suboptimality` — **Exact Duality Gap Certificate**: `f(x) - f(x*) ≤ ⟨∇f(x), x - s⟩`.
8. `fw_zero_gap_implies_optimal` — Zero duality gap certifies exact global optimality `f(x) ≤ f(x*)`.
9. `rank_subadditivity_step` — Single-step rank-1 atom bound `rank(X_{k+1}) ≤ rank(X_k) + 1`.
10. `fw_iterate_rank_bound_after_k_steps` — Inductive rank/sparsity bound `rank(X_k) ≤ k + 1`.
11. `away_step_drop_reduces_support` — Drop step strictly reduces active-set cardinality (`|S| - 1 < |S|`).
12. `nuclear_lmo_vs_svd_100x_at_n256` — Proves full SVD (`12 n^3`) costs `> 100×` rank-1 power-iter LMO (`2 p n^2`) at `n = 256, p = 15`.
13. `nuclear_lmo_asymptotic_collapse` — General `>= 60×` complexity collapse whenever `n ≥ 10 p`.

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
