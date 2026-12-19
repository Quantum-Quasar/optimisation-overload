# Ledger: GRPO Optimal Group-Size $G$ & Length-Normalized Advantage Variance Reduction
- **Directory:** `grpo-group-size-variance-opt/`
- **Audit Section(s):** Wave 39 — RL Post-Training & GRPO Variance Reduction
- **Verification Contract:** `python3 grpo-group-size-variance-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 39 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `FLOP-Optimal-G-Allocator`** | `[PROMISING]` | Optimal $G^*=8$ (`MSE=0.1133`) cuts MSE **4.03x** vs F1 ($G=2$) and **2.57x** vs F2 ($G=64$); two-stage adaptive probe boosts informative prompts **1.25x** vs static $G=16$ | Exact analytical MSE + budget conservation | Balances prompt-diversity variance $\sigma_b^2/M_{\text{eff}}$ against LOO within-group variance $\sigma_w^2/(M_{\text{eff}}(G-1))$ |
| **Algo 2: `LenNorm-Unbiased-LOO-GRPO`** | `[PROMISING]` | Eliminates **8.0x** length-penalty skew (spurious drift `1.397` $\to$ `3.47e-20`); cuts extreme-$p$ 1-in-8 fluke spike **1.32x** (`2.646` $\to$ `2.000`) | Exact FP64 LOO parity (`2.22e-16`) | Constant $1/L_{\max}$ + constant global scale removes both $1/L_i$ verbosity bias and $1/\hat{\sigma}_m$ difficulty distortion |
| **F1: Fixed Tiny Group ($G=2$)** | `[NOT PROMISING]` | **4.03x** higher MSE (`0.4566`); only `30.8%` active groups (`>=50%` degeneracy proved universally) | Exact | $p^2+(1-p)^2 \ge 1/2$ for all $p \in [0,1]$, plus $2\times$ LOO variance factor |
| **F2: Oversized Group ($G=64$)** | `[NOT PROMISING]` | **2.57x** higher MSE (`0.2908`); collapses $M_{\text{eff}}$ from `18.91` to `3.88` | Exact | Fixed FLOP budget $B_{\text{tot}}=256$ starves prompt diversity $M$ |
| **F3: Standard GRPO ($1/\hat{\sigma}_m + 1/L_i$)** | `[NOT PROMISING]` | **8.0x** length-penalty skew ($L=64$ vs $512$); spurious drift `1.397`; fluke spike `2.646` | Empirical + exact skew | Per-response $1/L_i$ under-penalizes verbose wrong answers; $1/\hat{\sigma}_m$ amplifies 1-in-$G$ flukes by $\sqrt{G-1}$ |

## Reusable Verified Primitives (For Other Problems)
- **`FLOPConstrainedGroupMSE`**: Closed-form active-prompt GRPO MSE model $\text{MSE}(G; B_{\text{tot}}) = (\sigma_b^2 + \sigma_w^2/(G-1)) / M_{\text{eff}}(G)$ with $M_{\text{eff}}(G) = \frac{B_{\text{tot}}}{c_{\text{prefill}}+G}\mathbb{E}_p[1 - p^G - (1-p)^G]$. Lives in `grpo-group-size-variance-opt/simulator.py` (`analytical_grpo_mse`, `optimize_group_size_flop_budget`) and `proofs.lean` (`g2_degeneracy_at_least_half`, `between_prompt_variance_blowup_f2`).
- **`UnbiasedConstantScaleLOO`**: Zero-sum $O(G)$ Leave-One-Out advantage $\frac{G}{G-1}(r_i - \bar{r})/\sigma_{\text{global}}$ paired with constant $1/L_{\max}$ token normalization. Lives in `simulator.py` (`compute_advantages_loo_unbiased`) and `proofs.lean` (`loo_scaled_identity`, `loo_zero_sum_invariant`, `constant_lmax_zero_length_bias`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** F1 — Fixed tiny group size $G = 2$ GRPO to maximize prompt count $M$.
  - **`breaks_at`:** $G = 2$ on any Bernoulli reward distribution: $p^2 + (1-p)^2 \ge 0.50$ universally ($69.2\%$ wasted rollouts on our RLVR mix), yielding `4.03x` higher MSE (`0.4566` vs `0.1133`).
  - **`salvage`:** Pairwise $G=2$ can be used strictly as a cheap initial filter only if followed by dynamic expansion on non-degenerate prompts.
  - **`closeness`:** Viable only for dense continuous scalar rewards (zero degeneracy) with negligible within-prompt trajectory variance ($\sigma_w^2 \ll \sigma_b^2$).
- **`kind`:** `regime_inversion`
  - **`strategy`:** F2 — Oversized group size ($G = 64$) under a fixed step rollout budget $B_{\text{tot}} = 256$.
  - **`breaks_at`:** $G \ge 32$ when $B_{\text{tot}} = 256$ ($M = B_{\text{tot}}/(c_{\text{prefill}}+G) < 8$), collapsing $M_{\text{eff}}$ to `3.88` and inflating total MSE by `2.57x` (`0.2908` vs `0.1133`).
  - **`salvage`:** Large $G \ge 32$ is valuable on ultra-hard prompts ($p < 0.02$) ONLY when $B_{\text{tot}}$ scales proportionally ($B_{\text{tot}} \ge 2048$).
  - **`closeness`:** Works if total batch rollout FLOPs scale up by $8\times$ so $M \ge 32$ prompts remain active per step.
- **`kind`:** `false_step`
  - **`strategy`:** F3 — Standard GRPO dividing advantages by per-group $\hat{\sigma}_m$ and normalizing token loss by per-response $1/L_i$.
  - **`breaks_at`:** Variable-length reasoning rollouts ($L \in [64, 512]$) with heterogeneous difficulties: creates exact `8.0x` per-token penalty skew (`1.397` spurious length drift) and $\sqrt{G-1} = 2.646$ fluke spikes on $p=0.05$ prompts.
  - **`salvage`:** Group mean centering $(r_i - \bar{r})$ remains unbiased when scaled by $\frac{G}{G-1}$ and a global constant denominator.
  - **`closeness`:** Only unbiased when all responses have identical fixed length $L_i \equiv L$ and all prompts have identical difficulty $p_m \equiv 0.5$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `FLOP-Optimal-G-Allocator` with asynchronous off-policy replay (`off-policy-replay-importance-clip/`) to reuse stage-1 probe trajectories across steps.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 39 (GRPO Group-Size & Length-Bias Optimization):** `[Empirical Note — Promising]` `FLOP-Optimal-G-Allocator` ($G^*=8$ under $B_{\text{tot}}=256$) cuts gradient MSE by `4.03x` vs $G=2$ and `2.57x` vs $G=64$, while `LenNorm-Unbiased-LOO-GRPO` eliminates the `8.0x` per-response $1/L_i$ length-bias skew (spurious drift `1.397` $\to$ `3.47e-20`) with exact FP64 LOO parity (`2.22e-16`, 10 Lean 4.36.0 theorems, `grpo-group-size-variance-opt/`).
