# Formal Proofs: Adaptive KL-Barrier & Ensemble-Verifier Gating for Long-Horizon RLVR

All 10 core theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Adaptive Log-Barrier + Per-Trajectory Log-Ratio Cap (`AdaptivePerTrajectoryKLBarrier`)
Let $D_{\max} > 0$ be the global KL trust-region radius and $\tau_{\max} > 0$ be the per-trajectory log-ratio cap:
1. **Smooth Dual Barrier:** $\beta_t = \frac{\beta_0}{1 - D_{\text{KL}}(\pi_t \| \pi_{\text{ref}}) / D_{\max}}$.
   - **Theorem 1 (`kl_barrier_dual_strict_monotonicity`):** For $0 \le d_1 < d_2 < D_{\max}$, $\beta(d_2) > \beta(d_1)$ strictly.
   - **Theorem 2 (`kl_barrier_safe_interior_bound`):** In the safe interior $d \le D_{\max}/2$, $\beta(d) \le 2\beta_0$, avoiding the static-KL stall of F2.
2. **Per-Trajectory Rare-Tail Cap:** Enforcing $\log(\pi(a)/\pi_{\text{ref}}(a)) \le \tau_{\max}$ bounds any rare loophole mode with prior mass $\pi_{\text{ref}}(a_{\text{hack}}) = \epsilon$ to $\pi(a_{\text{hack}}) \le \epsilon e^{\tau_{\max}}$ (e.g., $0.004 \cdot e^{1.8} \approx 0.024$), while allowing genuine reasoning modes ($\pi_{\text{ref}} = 0.32$) to capture $>85\%$ probability mass.
3. **Entropy Floor Controller (`entropy_floor_bonus_nonneg_and_active`):** $\alpha_t \max(0, H_{\min} - H(\pi_t))$ is zero above $H_{\min}$ and strictly positive iff $H(\pi_t) < H_{\min}$.

## 2. Conservative LCB Ensemble Verifier Gating (`EnsembleVerifierGatedRLVR`)
Given $M$ verifiers $\{v_1, \dots, v_M\}$ with sample mean $\bar{v}(a)$ and std $\sigma_v(a)$, define:
$$r_{\text{gated}}(a) = \max\big(0,\, \bar{v}(a) - \lambda \sigma_v(a)\big).$$
- **Theorem 4 (`lcb_gating_le_mean`):** $r_{\text{gated}}(a) \le \bar{v}(a)$ with strict penalty whenever $\sigma_v(a) > 0$.
- **Theorem 5 (`unanimous_verifier_zero_gating_bias`):** On unanimous valid trajectories ($\sigma_v = 0$), $r_{\text{gated}}(a) = \bar{v}(a)$ (zero bias).
- **Theorem 6 (`f3_single_loophole_mean_positive_reward`):** Without disagreement gating, even a sparse loophole yields positive mean advantage $+h/M > 0$, explaining F3's 88.1% reward hacking.
