# Ledger: Exact Softmax Partition-Function Z-Loss & QK-Norm Stabilizer
- **Directory:** `z-loss-logit-drift-stabilizer/`
- **Audit Section(s):** Wave 58 — Preventing FP8/BF16 Attention-Logit Explosion in 100+ Layer Transformers
- **Verification Contract:** `python3 z-loss-logit-drift-stabilizer/verify.py` (`PASS`)
- **Last Updated:** Wave 58 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `Exact-ZLoss-QKNorm-Guard`** | `[PROMISING]` | **`0/128`** FP8 overflow layers (`2.0403` max attn logit < `6.1048`), **`5.12x`** lower `max |log Z|` (`4.4902` vs `22.9788`), **exact CE parity** (`0.075466`) | Exact shift-invariant projection + Lean 4 (`logit_diff_shift_invariant`, `qknorm_below_fp8_exp_limit`) | Depth-scaled RMS QK-Norm caps attention logits while shift-invariant z-loss arrests `log Z` without distorting pairwise logits |
| **Algo 2: `SoftCap-ZLoss-Adaptive`** | `[PROMISING]` | **`0/128`** FP8 overflow layers (`5.5000` max attn logit), **`5.12x`** lower `max |log Z|` (`4.4897`), `0.079757` CE loss | Exact tanh bound + Lean 4 (`adaptive_zloss_inactive_below_tau`) | Smooth tanh soft-cap prevents overflow while adaptive `|log Z| > 0.5` gate leaves low-drift steps untouched |
| **F1: `Unregularized-FP8-Deep128`** | `[NOT PROMISING]` | **`123/128`** FP8 overflow layers, `0.0` entropy collapse, `max |log Z| = 22.9788`, **`diverged=True`** | Exact FP64 + Lean 4 (`unregularized_deep_exceeds_fp8`) | Residual/QK norm drift breaches FP8 `exp` limit (`6.1048`) by layer 6 |
| **F2: `Hard-Logit-Clamp-NoGrad`** | `[NOT PROMISING]` | **`4.158883`** CE loss (**`55.1x`** worse than Algo 1) | Exact FP64 + Lean 4 (`hard_clamp_zero_diff_saturated`) | Zero gradient outside `[-C, C]` stalls classification learning |
| **F3: `Excessive-ZLoss-OverReg`** | `[NOT PROMISING]` | **`3.281910`** CE loss (**`43.5x`** worse than Algo 1) + **`123/128`** attention overflow layers | Exact FP64 + Lean 4 (`overreg_zloss_dominates_ce`) | Excessive unprojected $\lambda_z = 2.5$ crushes output logits while leaving internal attention unnormalized |

## Reusable Verified Primitives (For Other Problems)
- **`ShiftInvariantZLossProjection`**: Projects $\nabla_z \lambda_z (\log Z)^2$ onto the common-mode $\mathbf{1}$-subspace so $\log Z \to 0$ with zero CE distortion (`z-loss-logit-drift-stabilizer/simulator.py:run_stabilizer_benchmark`, proved in `proofs.lean:logit_diff_shift_invariant`, `zloss_zero_at_equilibrium`).
- **`DepthScaledRMSQKNorm`**: RMS normalization of $Q, K$ with $\gamma_L = 1.65 / \sqrt{\ln L}$, guaranteeing attention logits stay strictly below FP8-E4M3 `exp` ceiling (`6.1048`) at $L \ge 128$ layers (`simulator.py:simulate_deep_attention_stack`, proved in `proofs.lean:qknorm_product_bound`, `qknorm_below_fp8_exp_limit`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** F1 — `Unregularized-FP8-Deep128`: train a 128-layer FP8 Transformer without QK-Norm or z-loss.
  - **`breaks_at`:** Depth $L \ge 6$ (`123/128` layers exceed FP8 `exp` limit `6.1048`; attention entropy collapses to `0.0`; `max |log Z| = 22.9788`; `diverged=True`).
  - **`salvage`:** Pre-norm residual structure works cleanly once QK-Norm (Algo 1) or tanh soft-cap (Algo 2) bounds pre-softmax logits.
  - **`closeness`:** Only survives in shallow ($L \le 12$) FP32 models with aggressive weight decay.
- **`kind`:** `false_step`
  - **`strategy`:** F2 — `Hard-Logit-Clamp-NoGrad`: replace smooth regularization with hard `clip(z, -C, C)`.
  - **`breaks_at`:** Immediately upon saturation (`|z| >= 2.0`): zero gradient stalls CE loss at `4.158883` (`55.1x` worse than Algo 1).
  - **`salvage`:** Confirms hard bounding of attention logits eliminates FP8 overflow (`0/128`), but requires smooth differentiable `c * tanh(z / c)` (Algo 2).
  - **`closeness`:** Requires straight-through estimator or smooth tanh soft-cap (`c >= 20` on output logits).
- **`kind`:** `counterexample`
  - **`strategy`:** F3 — `Excessive-ZLoss-OverReg`: apply large unprojected $\lambda_z = 2.5$ to output logits without QK-Norm.
  - **`breaks_at`:** Over-penalizes top-class logits (`3.281910` CE loss, `43.5x` worse than Algo 1) and does nothing for internal attention overflow (`123/128` layers overflow).
  - **`salvage`:** Output z-loss works when projected onto $\mathbf{1}$ with moderate $\lambda_z$ and paired with internal QK-Norm.
  - **`closeness`:** Only useful if $\lambda_z \le 10^{-3}$ and paired with QK-Norm/SoftCap on internal attention layers.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `DepthScaledRMSQKNorm` directly into FlashAttention-3 / Blackwell megakernel QK epilogues to eliminate HBM round-trips.
- [ ] Compose `Exact-ZLoss-QKNorm-Guard` with FP4 attention (MXFP4/NVFP4) where dynamic range is even tighter than FP8.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 58 (Z-Loss & QK-Norm Logit Stabilizer):** `[Empirical Note — Promising]` `Exact-ZLoss-QKNorm-Guard` and `SoftCap-ZLoss-Adaptive` eliminate all `123/128` FP8 attention-logit overflows in 128-layer Transformers and cut `max |log Z|` by `5.12x` with exact CE parity (`0.0755`), falsifying unregularized FP8 (`diverged`), hard clamping (`55.1x` worse CE), and over-regularized z-loss (`43.5x` worse CE) (`z-loss-logit-drift-stabilizer/`, 9 Lean 4.36.0 theorems).
