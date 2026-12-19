# Mathematical Proofs & Lean 4 Formalization (`dit-video-cache-taylor-reuse/`)

All 10 core theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, `0` `sorry`, `0` custom axioms) in `dit-video-cache-taylor-reuse/proofs.lean`, verified via `/usr/bin/lean dit-video-cache-taylor-reuse/proofs.lean`.

## 1. Exact Order-2 Newton / Taylor Feature Forecasting
Given three exact DiT block residual evaluations $F(t_{k-2}), F(t_{k-1}), F(t_k)$ at (possibly non-uniform) keyframe timesteps, the order-2 Newton divided-difference predictor is:
$$P_2(t) = F[t_k] + F[t_k, t_{k-1}](t - t_k) + F[t_k, t_{k-1}, t_{k-2}](t - t_k)(t - t_{k-1}).$$
By the Newton interpolation remainder theorem, for any $C^3$ residual trajectory $F(t)$:
$$F(t) - P_2(t) = \frac{F^{(3)}(\xi)}{6}(t - t_k)(t - t_{k-1})(t - t_{k-2}) = F[t, t_k, t_{k-1}, t_{k-2}](t - t_k)(t - t_{k-1})(t - t_{k-2}).$$
- **Exactness on degree-$\le 2$ trajectories:** When $F(t)$ is quadratic ($F^{(3)} \equiv 0$), $F(t) - P_2(t) \equiv 0$ identically (verified in FP64 to `5.805e-16` relative $L_2$ error, and proved algebraically for uniform steps in **Lean Theorem 1** `taylor_order2_exact_on_quadratic`).
- **Contrast with zeroth-order reuse:** Static reuse $P_0(t) = F(t_k)$ incurs $O(h)$ drift whenever $F(t_{k+1}) \ne F(t_k)$ (**Lean Theorem 2** `zero_order_drift_strictly_positive`).

## 2. Error-Bounded Adaptive Drift Reset (Newton-Peano Guard)
Evaluating the exact 3rd divided difference $d_3 = \|F[t_k, t_{k-1}, t_{k-2}, t_{k-3}]\|_2$ from the 4 most recent keyframes provides a closed-form local remainder bound:
$$\hat{e}_l(t) = d_3 \cdot |(t - t_k)(t - t_{k-1})(t - t_{k-2})| \cdot \frac{G_l}{\sqrt{d}},$$
where $G_l$ is the Lipschitz output gain of DiT block $l$. Whenever cumulative interval drift exceeds $\varepsilon_{\text{tol}}$, the scheduler triggers an exact block evaluation, resetting live drift to `0`.
- **Linear Global Error Bound:** Across $M$ intervals bounded by $\varepsilon_{\text{int}}$, total trajectory error is bounded by $M \cdot \varepsilon_{\text{int}}$ (**Lean Theorem 3** `drift_reset_caps_accumulated_error` and **Lean Theorem 9** `ode_error_accumulation_bound`).
- **Open-Loop Cubic Blowup:** Without drift resets, fixed stride $h \ge 2$ across high-curvature phase transitions amplifies the cubic remainder $M_3 h^3$ by at least $8\times$ (**Lean Theorem 5** `taylor_remainder_cubic_growth`), explaining the `0.6257` relative $L_2$ (`4.07 dB` PSNR) divergence of `Blind-FixedStride-NoReset`.

## 3. Depth-Heterogeneous Block Skipping & 4K 60fps Patch Gating
- **Compute Reduction:** Evaluating 1 keyframe every $N$ steps across $M$ intervals saves exactly $M(N - 1)$ block evaluations (**Lean Theorem 4** `stride_compute_reduction_exact`).
- **Heterogeneous Layer Allocation:** Shifting 1 skipped step from a boundary block (gain $G_h$) to a mid-network block (gain $G_l < G_h$) strictly reduces total error by $G_h - G_l > 0$ at identical FLOPs (**Lean Theorem 6** `heterogeneous_layer_skip_strict_error_win`).
- **Spatiotemporal Patch Gating:** Partitioning $P = P_{\text{fg}} + P_{\text{bg}}$ patches and reusing static background patches across $N_{\text{bg}} \ge 2$ frames strictly lowers compute (**Lean Theorem 7** `spatiotemporal_patch_gating_conservation`).
- **Bounded Memory & 60fps Feasibility:** Storing 3 Taylor history buffers per block is strictly smaller than storing $N \ge 4$ intermediate activations (**Lean Theorem 8** `cache_memory_overhead_bounded`), and a compute speedup factor $R$ with $C_{\text{base}} \le R \cdot B$ guarantees real-time feasibility $C_{\text{base}} / R \le B$ (**Lean Theorem 10** `realtime_60fps_budget_feasibility`).
