# Graveyard: Rejected / Failed Designs (`EF4-GradComp`)

Every rejected design below was empirically tested in `sim.py` and falsified with concrete quantitative failure thresholds.

## 1. Naive Blockwise FP4 Without Error Feedback (`naive_fp4_no_ef`)
- **Failure Mode:** Deadzone bias floor on ill-conditioned gradients.
- **Quantitative Threshold (`breaks_at`):** Whenever a 32-element block contains an outlier or high-curvature coordinate $> 24\times$ larger than smaller coordinates (since E2M1 smallest non-zero is `0.5` vs max `6.0`, mid-point threshold `0.25 / 6.0 = 1/24`), small coordinates round deterministically to `0.0` every step.
  - On the ill-conditioned quadratic ($\kappa = 1000, P = 8, T = 800$), final loss stalls at **`166.1565`** — **`16.03×` worse** than BF16 (`10.3661`) and `EF4-GradComp` (`10.3866`).
  - On the distributed 2-layer MLP (`28.6×` outlier channel), accuracy drops **`-4.1%`** (`70.8% -> 66.7%`, loss `+0.0367` vs `+0.0002` for `EF4-GradComp`).
- **Salvage:** Identical `3.76×` communication reduction; cured completely by adding local residual accumulation $v_t = g_t + e_t$, $e_{t+1} = v_t - Q(v_t)$.

## 2. Tensor-Wise FP4 Quantization Without Blockwise Scaling (`quantize_fp4_tensorwise`)
- **Failure Mode:** Catastrophic dynamic-range collapse under a single gradient outlier.
- **Quantitative Threshold (`breaks_at`):** On a `1,024`-parameter gradient vector with a single `100×` outlier (`g[0] = 10.0` vs $\sigma = 0.1$), a single global scale sets the E2M1 deadzone at `10.0 / 24 = 0.417`, zeroing out **`100.0%`** of all `1,023` non-outlier coordinates (`non_outlier_rel_err = 1.0000` vs `0.2029` for `B = 32` blockwise FP4 — a **`4.93×`** error blowup).
- **Salvage:** Saves `0.25 bits/param` of block-scale metadata, which is negligible compared to total gradient corruption. Blockwise scaling (`B = 32`, `4.25 bits/param`, `3.76×` compression) isolates the outlier to a single 32-element block (formalized in `proofs.lean:variance_reduction_blockwise_vs_tensorwise`).

## 3. Uncompensated Stochastic Rounding FP4 Without Error Feedback
- **Failure Mode:** $O(1/\sqrt{T})$ quantization variance floor vs $O(1/T)$ error-feedback cancellation.
- **Quantitative Threshold (`breaks_at`):** Although stochastic rounding is unbiased in expectation, on a `32`-element block with a `60×` outlier coordinate (`LSB = 0.25` vs normal coords `~0.05`), every step injects variance $\approx 0.05 \times 0.25$ per small coordinate. Over `T = 200` steps, the cumulative mean-gradient relative L2 error stays at **`0.1417`** vs **`0.0062`** for deterministic `EF4-GradComp` — **`22.96×` higher gradient estimation error**.
- **Salvage:** Stochastic rounding eliminates deterministic deadzone bias, but requires error feedback or variance-reduced averaging to match BF16 convergence speed.

## 4. Top-K Sparsification Without Error Feedback (`topk_sparsification`, $k = 12.5\%$)
- **Failure Mode:** Coordinate starvation + 16-bit index metadata overhead.
- **Quantitative Threshold (`breaks_at`):** At a matched `4.00 bits/param` budget (`12.5%` values $\times$ `(16-bit value + 16-bit index)`), Top-K permanently drops `87.5%` of coordinates per step on dense ill-conditioned spectra:
  - Quadratic final loss explodes to **`188.0281`** (**`18.14×` worse** than BF16).
  - Distributed MLP accuracy drops **`-13.0%`** (`70.8% -> 57.8%`, loss `0.9553` vs `0.8014` for `EF4-GradComp`).
- **Salvage:** Useful only on genuinely sparse embedding gradients; dense Transformer/MLP layers require dense 4-bit blockwise quantization + error feedback.
