# Graveyard: Rejected / Failed Designs (`pinn-spectral-bias-ntk-reweighting`)

Every rejected design below was empirically falsified on the 1D stiff Helmholtz PINN (`sim.py`) and backed by formal bounds in `proofs.lean`.

## 1. Fixed Equal Loss Weights (`fixed_weight`: $\lambda_u = 1, \lambda_r = 1$)
- **Failure Mode:** $O(\omega^4)$ NTK eigenvalue/trace disparity starves boundary-condition convergence (`proofs.lean:ntk_quartic_stiffness_disparity`, `stability_step_size_bottleneck`).
- **Quantitative Threshold (`breaks_at`):**
  - At $\omega = 6.0$ (`Tr_r/Tr_u = 10,808×`): L2 relative error stalls at **`0.3896`** (`BC_Err = 0.1825`, rate `0.110 / 100 steps`) — **`3.72×` worse** than `ntk_trace_adaptive` (`0.1046`).
  - At $\omega = 12.0$ (`Tr_r/Tr_u = 243,378×`): L2 error stalls at **`0.4319`** (`BC_Err = 0.2481`) — **`3.05×` worse** than `ntk_trace_adaptive` (`0.1415`).
  - At $\omega = 18.0$ (`Tr_r/Tr_u = 1,263,203×`): L2 error stalls at **`0.4433`** (`BC_Err = 0.1976`, weighted trace ratio `39,543.9×`) — **`2.35×` worse** than `ntk_trace_adaptive` (`0.1885`).
- **Salvage:** Only viable for non-stiff PDEs ($\omega \lesssim 2$) where `Tr_r / Tr_u` stays $O(1)$.

## 2. Naive Hardcoded Huge Boundary Penalty ($\lambda_u = 10^6, \lambda_r = 1$)
- **Failure Mode:** Reverse spectral starvation — over-weighting the BC block collapses the stable learning rate to $O(1 / (\lambda_u \operatorname{Tr}(K_{uu})))$, freezing interior PDE residual descent.
- **Quantitative Threshold (`breaks_at`):** At $\omega = 6.0$ (`400` steps), setting $\lambda_u = 10^6$ drives L2 relative error to **`0.9693`** (**`9.27×` worse** than `ntk_trace_adaptive`'s `0.1046` and even `2.49×` worse than plain `fixed_weight`).
- **Salvage:** Demonstrates that arbitrary static BC multipliers cannot substitute for curvature-aware NTK trace equalization (`W_TrRatio = 1.000`).

## 3. Unscaled Fixed Learning Rate Without NTK Curvature Normalization (`lr = 1e-3`)
- **Failure Mode:** Violates the GD stability ceiling $\eta \le 2 / \lambda_{\max}(K_{rr})$ (`proofs.lean:stability_step_size_bottleneck`).
- **Quantitative Threshold (`breaks_at`):** At $\omega = 18.0$ (`Tr_r / Tr_u > 1.26e6`), a standard `lr = 1e-3` explodes to **`||theta|| > 1e8` / divergence** within `15` iterations (`unscaled_lr_omega18_diverged = 1.0`).
- **Salvage:** Computing the exact block traces `Tr(K_uu)` and `Tr(K_rr)` every 20 steps yields both exact NTK weights and an automatic stability-calibrated step size.

## 4. Pure Gradient-Norm Balancing Without Curvature Normalization (`gradnorm_causal`)
- **Failure Mode:** Gradient norms $\|\nabla_\theta L_u\| = \|J_u^T r_u\|$ conflate residual magnitude $\|r_u\|$ with curvature $\|J_u\|$, causing weight overshoot once $r_u$ becomes small.
- **Quantitative Threshold (`breaks_at`):** Across $\omega \in \{6, 12, 18\}$, `gradnorm_causal` skews the weighted trace ratio to `0.152–0.791` (instead of `1.000`), leaving L2 error **`1.20×–2.12×` higher** than `ntk_trace_adaptive` (`0.1963` vs `0.1046` at $\omega=6$; `0.2997` vs `0.1415` at $\omega=12$; `0.2266` vs `0.1885` at $\omega=18$).
- **Salvage:** Still outperforms `fixed_weight` by `1.44×–1.98×` and strongly reduces BC error (`0.0021–0.0054`), making it a useful secondary heuristic when full Jacobian traces are unavailable.
