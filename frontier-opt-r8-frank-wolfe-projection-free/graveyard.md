# Graveyard: Rejected Naive Constrained-Optimization Designs

Each entry documents a classic constrained-optimization bottleneck that fails quantitatively compared to Projection-Free Frank-Wolfe and Away-Step Frank-Wolfe.

---

## 1. `[NOT PROMISING]` Projected Gradient Descent with Full `O(n^3)` SVD Nuclear-Norm Projection
- **Idea:** Enforce `||X||_* <= tau` in matrix completion by running a full SVD (`np.linalg.svd`) + singular-value simplex projection at every gradient step.
- **Breaks At:** Matrix dimensions `n >= 128`, where full `O(n^3)` SVD dominates runtime (`12 · n^3` FLOPs vs `2 · p · n^2` for rank-1 power-iteration LMO — proven `> 100×` FLOP gap at `n = 256, p = 15` in `nuclear_lmo_vs_svd_100x_at_n256`).
- **Quantitative Failure Mode:**
  - At `n = 256` (35 iterations), `PGD-FullSVD` takes **`~4,317 ms` (`123.3 ms/iter`)** vs **`103.8 ms` (`2.97 ms/iter`)** for `FW-Rank1LMO` (**`41.6×` slower wall-clock**), and produces denser intermediate factors without an observable duality-gap stopping certificate.

## 2. `[NOT PROMISING]` Standard Frank-Wolfe on Sparse Polytope Faces (Zigzagging Stagnation)
- **Idea:** Use vanilla Frank-Wolfe (`x_{k+1} = (1 - γ) x_k + γ e_{j_min}`) on simplex-constrained quadratic minimization when the optimum `x*` lies on a sparse boundary face (`s* = 8` out of `d = 200`).
- **Breaks At:** Late-stage convergence near the active face, where FW can only add vertices and cannot directly remove obsolete active vertices — forcing `O(1/k)` sublinear zigzagging between face corners.
- **Quantitative Failure Mode:**
  - After `250` iterations on `d = 200`, `Standard-FW` stalls at **`obj = 3.655e-4`, `gap = 1.454e-3`, `support = 13`** (retaining 5 spurious vertices).
  - **Solved by Away-Step FW (`AwayStep-FW`):** Using `52` away steps (`3` drop steps), AFW achieves linear convergence to **`obj = 2.122e-26`, `gap = 9.891e-14`** (**`1.47 × 10^10×` tighter duality gap**) and recovers the exact ground-truth sparse support **`s* = 8`**.

## 3. `[NOT PROMISING]` Fixed Step Size `γ_k = 2 / (k + 2)` Without Exact Line Search on Quadratics
- **Idea:** Use the oblivious open-loop Frank-Wolfe step size `γ_k = 2 / (k + 2)` instead of closed-form exact line search `γ* = clip(-<g, d> / ||A d||^2, 0, γ_max)`.
- **Breaks At:** Early and mid-stage quadratic optimization, where open-loop step sizes cannot take maximal drop steps (`γ = γ_max`) in Away-Step FW and systematically under-step along exact quadratic descent directions.
