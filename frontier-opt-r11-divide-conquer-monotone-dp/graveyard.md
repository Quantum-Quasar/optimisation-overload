# Falsification Graveyard — Rejected Naive Designs

All dead ends below were quantitatively verified in `sim.py` (`seed=42`).

## 1. `[NOT PROMISING]` Naive `O(K N^2)` Full-Scan Partition DP
- **Design**: For every stage `k` and prefix endpoint `i`, scan all valid split points `j ∈ [k - 1, i - 1]`.
- **Failure Mode**: Ignores optimal-split monotonicity `opt[k][m1] <= opt[k][m2]`, evaluating `~K N^2 / 2` transitions (`15.77M` at `N = 1024, K = 32`) instead of `O(K N log N)` (`285K`).
- **Measured Impact (`N = 1024, K = 32`)**: **`741.25 ms`** vs **`20.22 ms`** for Divide-and-Conquer DP — **`36.66×` slower** and **`55.25×` more state transitions** for the exact same bit-identical optimal cost (`diff = 0.00e+00`).
- **`breaks_at`**: `N >= 256` (`8.0×` slower at `N=256`, `15.4×` at `N=512`, `36.7×` at `N=1024`).

## 2. `[NOT PROMISING]` Greedy Equal-Sum Pipeline Partitioning Heuristic
- **Design**: Avoid DP entirely by cutting a new pipeline stage whenever cumulative layer compute reaches `S[N] / K`.
- **Failure Mode**: Greedy prefix cutting is blind to heavy tail layers (e.g., bimodal MoE blocks or heavy LM heads), overshooting early stages and starving or overloading trailing stages.
- **Measured Impact (`N = 64, K = 8`, bimodal `[1.0]*56 + [12.0]*8`)**: L2 imbalance cost jumps to **`3494.0`** vs true global optimum **`3028.0`** (**`+15.4%` worse**).
- **`breaks_at`**: Any heterogeneous / bimodal layer distribution where `max(w) > 0.5 * S[N]/K`.

## 3. `[NOT PROMISING]` Applying Divide-and-Conquer DP to Non-Quadrangle Concave Costs
- **Design**: Deploy `partition_dp_dc` on a concave capped stage cost `C(l, r) = min(S[r] - S[l], cap)` without verifying the Quadrangle Inequality.
- **Failure Mode**: Concave costs violate the Quadrangle Inequality (proved formally in Lean 4 Theorem 14: `concave_capped_cost_breaks_quadrangle`), destroying split-point monotonicity `opt[k][m1] <= opt[k][m2]`. Divide-and-conquer prunes the true global optimum!
- **Measured Impact (`N = 48, K = 6, cap = 12.0`)**: **`18` split-monotonicity violations** in the true DP table; D&C returns suboptimal cost **`28.45`** vs true optimum **`27.56`**.
- **`breaks_at`**: Any cost `C` where `C(l1, r1) + C(l2, r2) > C(l1, r2) + C(l2, r1)` (strictly concave / submodular saturation costs).
