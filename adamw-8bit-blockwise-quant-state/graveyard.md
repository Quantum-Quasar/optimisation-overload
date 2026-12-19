# Falsification Graveyard: Rejected Naive Optimizer-State Quantization Designs

Four naive or under-granular AdamW state quantization designs falsified quantitatively by `sim.py` and formalized in `proofs.lean`:

## 1. Naive Tensor-Wise Linear INT8 AdamW (`global absmax` scale)
- **Failure Mode (`known_barrier` / second-moment underflow):** A single `1%` outlier channel (`c ~ 800..2500`) inflates the global `v_t` scale by `10^6×`, pushing normal parameters below `s_max / (2 * 255)` so nearest-integer linear quantization collapses `v_t -> 0` (proven in `linear_int8_underflow_counterexample`). Division by `sqrt(0) + eps` triggers `1/eps` (`10^8×`) step-size explosion.
- **Quantitative Breakdown:** **`8,164` second-moment underflows** on `dense_heavy_tail` (`1,269` on `sparse_heavy_tail`) $\implies$ **immediate `INF` divergence**.

## 2. Naive Tensor-Wise Linear 4-Bit AdamW (`16` uniform levels)
- **Failure Mode (`known_barrier` / extreme quantization collapse):** With only `15` positive levels across a global absmax scale, virtually every non-outlier parameter collapses to `v_t = 0`.
- **Quantitative Breakdown:** **`8,180` second-moment underflows** on `dense_heavy_tail` (`1,285` on `sparse_heavy_tail`) $\implies$ **immediate `INF` divergence**.

## 3. Coarse-Block 4-Bit Dynamic-Exponent AdamW (`B = 2048`)
- **Failure Mode (`regime_inversion` / outlier blast radius):** Although dynamic-exponent floor clamping prevents `v_t = 0` underflow (`0` underflows, `7.969×` HBM cut), pairing only `4` bits (`15` positive log levels) with coarse `B = 2048` blocks lets outlier channels dominate `4×` wider parameter blocks (proven in `outlier_block_granularity_reduction`).
- **Quantitative Breakdown:** Final loss degrades **`11.73×`** vs. FP32 on `dense_heavy_tail` (`1.5347` vs. `0.1309`) and **`7.43×`** on `sparse_heavy_tail` (`1.8186` vs. `0.2446`), whereas `B = 256` recovers `3.6×` better loss (`0.4261` dense / `0.4954` sparse).

## 4. Coarse-Block 8-Bit AdamW (`B = 2048`) Under High-Sparsity Heavy-Tailed Gradients
- **Failure Mode (`regime_inversion` / sparse outlier dilution):** On `85%`-sparse gradients (`sparse_heavy_tail`), `B = 2048` captures `8×` more clean parameters inside each outlier block than `B = 256`, while saving only `0.027 B/param` (`2.004` vs. `2.031 B/param`, `<1.4%` extra HBM).
- **Quantitative Breakdown:** Final loss degrades from **`1.1277×` FP32** (`B = 256`) to **`1.6391×` FP32** (`B = 2048`), making `B = 256` strictly superior in the sparse heavy-tailed regime.
