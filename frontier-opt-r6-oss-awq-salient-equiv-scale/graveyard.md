# Graveyard — `[NOT PROMISING]` INT4 Scaling Baselines & Failure Modes

## 1. `[NOT PROMISING]` Naive Group-Wise INT4 RTN Without Activation-Aware Scaling (`alpha = 0`)
- **Failure Mode:** Quantizing all input channels equally (`s = 1`) forces top-1% high-activation salient channels (e.g., $22\times$ larger RMSNorm-scaled activations) to share a coarse INT4 step size with non-salient channels. Because output error scales as $x_j^2 (\Delta w_j)^2$, just 1% of channels dominate >70% of total layer MSE.
- **Breaks At:** Any LLM linear layer with emergent activation outliers ($\ge 10\times$ channel magnitude ratio): MSE stalls at `0.093126` (`18.703 dB` SQNR), **3.08× worse** than AWQ (`0.030271`, `23.583 dB`).
- **Replacement:** Activation-aware per-channel equivalence scaling `s_j = mean(|X_j|)^alpha` fused into preceding RMSNorm.

## 2. `[NOT PROMISING]` Weight-Magnitude-Only Channel Scaling (Ignoring Activations)
- **Failure Mode:** Selecting scales solely from weight norms (`s_j = mean(|W_j|)^0.5`) completely misses activation salience—salient channels in LLMs have normal weight magnitudes but massive input activations.
- **Breaks At:** All activation-outlier layers: yields MSE `0.092369` (`1.01×` vs naive RTN, essentially zero gain).
- **Replacement:** Measure per-channel activation scale `mean(|X_j|)` on a tiny calibration batch (`mit-han-lab/llm-awq`).

## 3. `[NOT PROMISING]` Unbounded / Over-Aggressive Activation Scaling (`alpha >= 1.5`, e.g., `alpha = 2.0`)
- **Failure Mode:** Setting `alpha = 2.0` makes $s_j \propto x_j^2$ enormous on salient channels, inflating the shared group quantization step $\Delta'$ so severely that the remaining 99% of non-salient channels in the group underflow to zero (formalized in `proofs.lean` via `quant_error_crossover_iff` and `overscaling_degrades_nonsalient`).
- **Breaks At:** `alpha = 2.0` explodes output MSE to `0.973299` (`8.511 dB` SQNR) — **10.45× worse** than naive RTN!
- **Replacement:** Bounded grid search over `alpha in [0, 1]` (`n_grid = 20`) with geometric scale normalization `s / sqrt(max(s) * min(s))`.

## 4. `[NOT PROMISING]` Runtime Unfused Rescaling (`(X / s) @ Q(diag(s) W)`) Instead of RMSNorm Absorption
- **Failure Mode:** Applying `X / s` explicitly at inference time adds an extra elementwise division/multiplication pass over activations (`B * D_in` extra FLOPs and extra HBM read/write traffic per layer).
- **Breaks At:** Memory-bandwidth-bound autoregressive decode (`B = 1..8`).
- **Replacement:** Fold `s^{-1}` offline into the preceding RMSNorm gain $\gamma' = \gamma / s$ for **0** extra runtime FLOPs and exact bit-level algebraic equivalence (`4.88e-15` max diff).
