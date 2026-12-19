# Lean 4 Formal Convex Descent & Lyapunov Potential-Function Meta-Framework (`frontier-opt-r8-lean4-convex-descent-lyapunov`)

Formally verifies the core theorems of first-order & second-order optimization in **pure Lean 4 (`Init`-only, 0 `Mathlib`, 0 `sorry`, 0 custom `axiom`s)**, paired with a deterministic Python **Lyapunov Potential Auditor** (`sim.py`) that verifies exact discrete Lyapunov energy monotonicity `E_{k+1} <= E_k` at every step across GD, Nesterov AGM, Preconditioned GD, Non-Convex PL-GD, and Negative-Curvature Saddle Escape.

---

## Verified Lyapunov Auditor Metrics (`sim.py` / `verify.py`, 200 Steps)

| Algorithm | Objective | Init Gap | Final Gap | Lyapunov Violations | Non-Monotone Obj Steps | Max Lyapunov $\Delta E_k$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `GD (eta=1/L)` | `ConvexQuad(k=100)` | `4.571e+02` | `3.13e-02` | **0** | 0 | `-1.93e-01` |
| **`Nesterov-AGM`** | `ConvexQuad(k=100)` | `4.571e+02` | **`5.59e-05`** (`560×` vs GD) | **0** | **60** | `-1.98e-02` |
| **`Precond-GD (k'=10)`** | `ConvexQuad(k=100)` | `4.571e+02` | **`8.65e-20`** | **0** | 0 | `-1.03e-20` |
| **`PL-GD (non-convex)`** | `NonConvex-PL(d=32)` | `9.312e+01` | **`7.80e-105`** | **0** | 0 | `-1.72e-104` |

- **Saddle Escape (`f(x, y) = 0.5 x^2 - 0.5 y^2 + 0.25 y^4` at `(0, 0)`):** `GD` stalls at `f = 0.0000`, while negative-curvature step (`v = (0, 1)`, `min_eig = -1.0`, `eta = 0.5`) escapes to **`f = -0.109375`** (`decrease = 0.109375`).

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Pure Lean 4 (`Init`-only; **19 `theorem` declarations**, `0` `sorry`, `0` `import Mathlib`, `0` custom `axiom`s):

1. `smooth_descent_lemma_exact` — Exact scaled descent lemma `2*L*f_next + g2 <= 2*L*f_curr` at `eta = 1/L`.
2. `smooth_descent_general_step` — Strict decrease for any `0 < eta < 2/L` and `g2 > 0`.
3. `smooth_overshoot_instability` — Quadratic upper bound strictly rises when `eta > 2/L`.
4. `pl_one_step_contraction` — PL + smoothness implies exact one-step contraction `L * gap_next <= (L - mu) * gap`.
5. `pl_contraction_factor_lt_one` — `0 < mu <= L → L - mu < L`.
6. `pl_k_step_geometric_decay` — Exact $k$-step geometric linear convergence `L^k * gap(k) <= (L - mu)^k * gap(0)`.
7. `strong_convexity_implies_pl` — Exact algebraic proof that strong convexity implies PL on 1D quadratics.
8. `convex_quadratic_first_order_bound` — Exact supporting hyperplane inequality `a*x^2 + 2*a*x*(y - x) <= a*y^2`.
9. `lyapunov_telescoping_monotone` — `∀ t, E(t+1) <= E(t) → ∀ k, E(k) <= E(0)`.
10. `nesterov_lyapunov_monotone_and_bound` — Nesterov discrete Lyapunov potential `E_{k+1} <= E_k` implies `A_k * gap_k <= E_0`.
11. `nesterov_weight_quadratic_growth` — Exact `2 * A_k = k * (k + 1) >= k^2` (`O(1/k^2)` rate).
12. `rate_dominance_inv_k2_vs_inv_k` — Strict dominance `O(1/k^2) < O(1/k)` for all `k >= 2`.
13. `pow2_gt_sq` — Exponential linear convergence `O(2^-k)` strictly beats `O(1/k^2)` for all `k >= 5`.
14. `negative_curvature_saddle_escape` — Strict function decrease `6*f_next < 6*f_curr` along negative curvature `v^T H v = -gamma < 0`.
15. `preconditioning_contraction_improvement` — `kappa' < kappa → (1 - 1/kappa') < (1 - 1/kappa)`.
16. `preconditioning_composition_transitive` — Transitive composition of condition-number reductions.
17. `gd_suboptimality_o_inv_k_aux` & `gd_suboptimality_o_inv_k_bound` — Exact GD `O(1/k)` bound `k * gap_k <= D0`.
18. `nesterov_non_monotone_objective_witness` — Formal witness of `f_next > f_curr` with `E_next < E_curr`.

---

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
