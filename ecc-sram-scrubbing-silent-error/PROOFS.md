# Mathematical Proofs: `ecc-sram-scrubbing-silent-error`

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Proactive Scrubbing DBU Suppression
Under Poisson single-bit upset (SBU) rate $\lambda$, the probability that a second upset strikes the same ECC codeword during dwell window $T$ scales linearly with $T$ (`shorter_scrub_period_cuts_exposure`). Scrubbing every $T_{\text{scrub}} = 120\text{ s}$ instead of waiting $T_{\text{dwell}} = 18{,}000\text{ s}$ cuts memory SBU$\to$DBU accumulation by $150\times$ (`proactive_scrub_150x_dwell_reduction`) while consuming $< 0.03\%$ of B200 HBM bandwidth (`b200_scrub_bw_below_3bps`).

## 2. Fused LayerNorm Checksum Guard & 100x SDC Reduction
Piggybacking row-sum ($\sum_i y_i = 0$) and L2-norm ($\frac{1}{D}\sum_i y_i^2 \approx 1$) checks onto the LayerNorm epilogue adds `0` extra HBM passes (`fused_guard_zero_extra_hbm_passes`) and only $14\text{ bps}$ ($0.14\%$) compute overhead, keeping combined overhead strictly below $30\text{ bps}$ ($0.30\%$) (`combined_overhead_below_30bps`). Catching $99.6\%$ of logic-path SDCs ($250\times$ cut, `layernorm_guard_logic_sdc_reduction_250x`) and $95\%$ of escaped memory DBUs ($3000\times$ combined memory cut, `combined_mem_sdc_reduction_3000x`) reduces total undetected cluster SDC rate by $> 100\times$ (`combined_cluster_sdc_reduction_over_100x`).
