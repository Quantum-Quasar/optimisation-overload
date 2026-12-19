# Graveyard: Failed & Rejected Designs (`frontier-opt-r1-flashattn4-lazy-rescale-opt`)

Every rejected design below is paired with its exact quantitative `breaks_at` threshold verified by `sim.py` and `verify.py`.

## 1. Excessive Deferred Rescale Threshold (`tau >= 12.0` in FP16 / `tau >= 89.0` in FP32)
- **Kind:** `counterexample`
- **Strategy:** Push the FlashAttention-4 deferred rescaling threshold `tau` arbitrarily high (`tau = 12.0..16.0` in FP16) to eliminate 100% of rescaling passes even on extreme monotonically increasing logit ramps.
- **Breaks At:** Exact dynamic-range boundary **`tau > ln(65504) = 11.09`** in FP16 (verified in `check_fp16_tau_overflow_wall`: `tau = 8.0` is finite, **`tau = 12.0` overflows `exp(tau)` to `inf`**, producing `NaN` via `inf / inf`), and **`tau > 88.72`** in FP32.
- **Salvage:** Safe deferred rescaling (`tau = 2.0`, where `exp(2.0) = 7.39`, or `tau <= 4.0` in FP16 / `<= 8.0` in FP32) preserves exact mathematical invariance (`lazy_rescale_deferred_shift_invariance` in `proofs.lean`, `< 1e-13` FP64 parity) while eliminating `95.5%–100.0%` of active rescales.

## 2. Unconditional Online-Softmax Rescaling (Standard FlashAttention-2)
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Execute `alpha = exp(m_old - m_new); O = O * alpha + P @ V` on every KV tile regardless of whether `m_new == m_old`.
- **Breaks At:** Hopper/Blackwell non-GEMM vector-unit (`FFMA`) bottleneck: on `L = 2048, B_c = 64` (`T = 32` tiles), unconditional rescaling wastes **`86.3%`** of active `O`-rescale vector FLOPs on i.i.d. logits (`93.2%` including causal upper triangle) and **`100.0%`** on BOS attention-sink workloads, leaving `3.64×–4.08×` non-GEMM speedup on the table.
- **Salvage:** Exact `tau = 0` identity skip (`m_new == m_old -> scale = 1`) requires only a 1-instruction per-row predicate (`m_tile > m_old`) and eliminates `63.8%–100.0%` of active rescales with zero numerical drift.

## 3. Full-Grid Causal Masking Without Upper-Triangle Tile Skip
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Execute all `T^2` tiles (`Q_i @ K_j^T` GEMM + `exp` + `-inf` masking + `P @ V`) and rely solely on elementwise `-inf` masking to zero out future tokens.
- **Breaks At:** Any causal sequence with `T >= 2` tiles (`causal_skip_strictly_reduces_tiles` in `proofs.lean`): at `L = 2048, B_c = 64` (`T = 32`), full-grid execution computes **`496 / 1024`** (`48.4%`, approaching `50%` as `T -> inf`) completely dead upper-triangle tiles, wasting nearly half of all Tensor Core GEMMs, SFU `exp2` calls, and HBM KV loads.
- **Salvage:** Only necessary for non-causal bidirectional encoders (BERT/ViT) where no upper-triangle zero block exists.

## 4. Naive `tau > 0` Skip Updating `m_new` Without Rescaling `O` (Broken Approximation)
- **Kind:** `false_step`
- **Strategy:** Skip `O <- O * exp(m_old - m_new)` when `0 < m_tile - m_old <= tau`, while mistakenly still updating `m_i <- m_tile` and computing `P_ij = exp(S_ij - m_tile)`.
- **Breaks At:** Any tile with `0 < m_tile - m_old <= tau`: `O_old` remains scaled by `exp(-m_old)` while `P_ij V_j` is scaled by `exp(-m_tile)`, silently distorting the relative weight of prior tokens by `exp(m_tile - m_old)` (up to **`7.39×` weight corruption** at `tau = 2.0`!).
- **Salvage:** The mathematically exact deferred-rescale rule keeps **`m_i` frozen at `m_old`** whenever `O` rescaling is skipped, so both `O_old` and `P_ij = exp(S_ij - m_old)` share the exact same reference `m_old` (`max_abs_err <= 6.22e-15`).
