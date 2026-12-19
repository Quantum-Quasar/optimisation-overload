# Ledger: Certified Machine Unlearning via Exact Low-Rank Hessian-Free Influence Removal
- **Directory:** `unlearning-lowrank-certified-del/`
- **Audit Section(s):** Wave 34 — Certified Machine Unlearning & Verifiable Deletion
- **Verification Contract:** `python3 unlearning-lowrank-certified-del/verify.py` (`PASS`)
- **Last Updated:** Wave 34 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `ExactWoodburyLowRankUnlearn`** | `[PROMISING]` | **710.33x** FLOP reduction vs full retrain (**86.33x** vs F3) at $n=10^4, d=4096, m=16$ | Exact FP64 (`max_abs_err = 2.47e-15`) | Exact rank-$m$ Sherman-Morrison-Woodbury downdate in $O(m^3 + m d^2)$ |
| **Algo 2: `HessianFreeCertifiedInfluence`** | `[PROMISING]` | True L2 err **3.68e-6** with valid certificate **4.05e-5** ($\sigma_{\text{cert}} = 1.96\times 10^{-4}$); **116.38x** FLOP & **1,024x** mem savings vs F3 | Certified bound (`3.68e-6 <= 4.05e-5`) | Hessian-free CG HVPs ($O(d)$ workspace) + exact strong-convexity gradient norm bound |
| **F1: `NaiveGradientAscentUnlearn`** | `[NOT PROMISING]` | L2 err **8.539** (**2,318,218x** worse than Algo 2); residual bound **204.53** | Diverges | Unconstrained ascent on $D_f$ overshoots and destroys retain-set optimality |
| **F2: `FirstOrderDiagonalInfluence`** | `[NOT PROMISING]` | L2 err **0.158** (**87.11%** rel err vs true delta; **42,839x** worse than Algo 2) | Biased | Ignoring off-diagonal Hessian entries fails under correlated features ($\rho = 0.85$) |
| **F3: `FullHessianDirectInversion`** | `[NOT PROMISING]` | **46.35 GFLOPs** (**86.33x** vs Algo 1) and **128.0 MB** dense Hessian (**1,024x** vs Algo 2) at $d=4096$ | Exact | Hits $O(d^3)$ compute and $O(d^2)$ memory walls at high dimension |

## Reusable Verified Primitives (For Other Problems)
- **`ExactWoodburyRankMDowndate`**: Exact FP64 rank-$m$ deletion $\theta^*_{-f} = \theta^* - U(I_m - X_f U)^{-1}(y_f - X_f \theta^*)$ (`exact_woodbury_unlearn` in `unlearning-lowrank-certified-del/simulator.py`, Lean 4 `woodbury_flops_strict_reduction`, `sherman_morrison_scalar_downdate_identity`).
- **`StrongConvexityDeletionCertificate`**: Verifiable deletion distance $\|\hat{\theta} - \theta^*_{-f}\|_2 \le \|\nabla L_{-f}(\hat{\theta})\|_2 / \lambda$ and $(\varepsilon,\delta)$-unlearning noise calibration via Hessian-free CG (`hessian_free_certified_unlearn`, Lean 4 `strong_convexity_certified_distance_bound`, `residual_zero_implies_exact_minimizer`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** F1 — Unconstrained gradient ascent on forget set $D_f$.
  - **`breaks_at`:** Any multi-step ascent ($\eta \lambda > 2$ or 5 steps at $\eta=0.05$): parameter L2 error explodes to 8.539 (2.32Mx worse than Algo 2) with vacuous residual bound 204.53.
  - **`salvage`:** Forget-set gradient computation $\nabla L_f(\theta^*)$ is useful only as the RHS of a Hessian-preconditioned Newton-CG solve.
  - **`closeness`:** Never provides a verifiable deletion certificate without retain-set Hessian preconditioning.
- **`kind`:** `false_step`
  - **`strategy`:** F2 — Approximating $H_{-f}^{-1}$ with $\text{diag}(H_{-f})^{-1}$ for one-step influence removal.
  - **`breaks_at`:** Feature correlation $\rho \ge 0.5$ (at $\rho = 0.85$, incurs 87.11% relative error vs true deletion delta and 42,839x larger L2 error than Algo 2).
  - **`salvage`:** Useful as a diagonal Jacobi preconditioner *inside* Hessian-free CG, never as a standalone inverse.
  - **`closeness`:** Only accurate when features are nearly orthogonal ($\rho \approx 0$).
- **`kind`:** `hardware_wall`
  - **`strategy`:** F3 — Materializing and directly inverting the full $d \times d$ Hessian per unlearning request.
  - **`breaks_at`:** $d \ge 4096$ (requires 128.0 MB dense FP64 Hessian and 46.35 GFLOPs per deletion — 1,024x more workspace than Algo 2 and 86.33x more FLOPs than Algo 1).
  - **`salvage`:** Exact reference for small-dimension ($d \le 128$) unit tests.
  - **`closeness`:** Only viable for tiny linear heads with $d \le 256$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `HessianFreeCertifiedInfluence` to LoRA adapter layers with Nyström-preconditioned CG for 5x faster convergence on ill-conditioned Hessians.
- [ ] Compose with `zero-overhead-dp-sgd-ghost-clip` to unify training-time DP with certified deletion-time unlearning.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 34 (Certified Machine Unlearning):** `[Empirical Note — Promising]` `ExactWoodburyLowRankUnlearn` achieves exact FP64 deletion (`max_abs_err = 2.47e-15`) at `710.33x` lower FLOPs than retraining, while `HessianFreeCertifiedInfluence` certifies nonlinear L2-logistic deletion to `3.68e-6` L2 error (`bound = 4.05e-5`, `42,839x` tighter than diagonal Hessian, `1,024x` smaller workspace than dense Hessian) (`unlearning-lowrank-certified-del/`, 10 Lean 4.36.0 theorems).
