# Graveyard: Rejected Naive MoE Optimal Transport Routing Designs

Each entry records a naive Sinkhorn / MoE load-balancing approach that fails numerically or computationally on imbalanced MoE router logits (`T = 128` tokens, `E = 16` experts, `tol = 1e-6`).

---

## 1. `[NOT PROMISING]` Naive Multiplicative Sinkhorn-Knopp in Linear Domain
- **Idea:** Precompute `K = exp(S / ε)` in FP64 and iterate `u = r / (K @ v)`, `v = c / (K^T @ u)`.
- **Breaks At:** `ε <= 0.005` in FP64 (and `ε <= 0.04` in FP32), where `max(|S|) / ε > 709` (`> 88.7` in FP32) overflows/underflows `exp(S / ε)` to `inf` or `0.0`.
- **Quantitative Failure Mode:**
  - At `ε = 0.005` (`T = 128, E = 16`), `K = exp(S / 0.005)` immediately hits IEEE-754 FP64 overflow/underflow on iteration 1 (`100% NaN` routing plan, `marginal_err = inf`).
  - Formally bounded in `naive_sinkhorn_fp64_underflow_bound` (`709 < 4 * 200`).

## 2. `[NOT PROMISING]` Unaccelerated Log-Domain Sinkhorn at Low Temperature (`ε <= 0.02`)
- **Idea:** Stabilize Sinkhorn in log space (`LSE` dual updates) without fixed-point acceleration.
- **Breaks At:** Sharp near-permutation temperatures `ε <= 0.02`, where the Hilbert projective metric contraction rate `ρ → 1` causes severe linear-convergence stagnation.
- **Quantitative Failure Mode:**
  - Takes `323` iterations at `ε = 0.05` (vs `52` for `AA-LogSinkhorn`, **6.21×** slower).
  - Fails to reach `1e-6` tolerance within `2000` iterations at `ε = 0.02` (`err = 2.2e-5`), whereas `AA-LogSinkhorn` converges in **`273` iterations** (`err = 9.7e-7`, **>7.3×** speedup).
  - At `ε = 0.005`, plain Log-Sinkhorn stalls at `err = 2.9e-3` after `2000` iterations — **160× worse** marginal error than `AA-LogSinkhorn` (`1.8e-5`).

## 3. `[NOT PROMISING]` Greedy Top-1 Argmax Routing Without OT Balancing
- **Idea:** Route each token greedily to `argmax_e S_{t,e}` without Sinkhorn capacity constraints.
- **Breaks At:** Any realistic hot-expert bias (`expert_bias ∈ [-1.2, +1.2]`), where hot experts receive `> 2.5×` their balanced capacity `T / E` while cold experts starve, causing severe token dropping or straggler latency in All-to-All MoE dispatch.

## 4. `[NOT PROMISING]` Unregularized / Ungauged Anderson Acceleration on Both `(u, v)`
- **Idea:** Apply unregularized Anderson Acceleration jointly to the `(T + E)`-dimensional vector `(u, v)` without gauge-fixing `v[0] = 0` or Tikhonov regularization.
- **Breaks At:** Rank-deficient Gram matrices `dR^T dR` induced by the continuous gauge symmetry `(u + c, v - c)` (`dual_potential_gauge_invariance`), causing `LinAlgError` or oscillating dual jumps, plus `O(m^2 T)` instead of `O(m^2 E)` AA solve overhead. Fixing `v[0] = 0` and accelerating only the `E`-dimensional dual `v` eliminates both rank deficiency and overhead.
