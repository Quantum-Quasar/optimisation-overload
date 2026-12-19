# Graveyard: Rejected Naive Quantized Attention Designs (`frontier-opt-r1-sageattention-smooth-qk-opt`)

All 4 entries below are falsified with exact quantitative `breaks_at` thresholds on peaked LLM attention (`N=512, d=128, seed=42`) with realistic channel-wise DC outliers on `K` (`±29..44`) and `V` (`±15.5..21`).

## 1. Naive Unsmoothed Per-Warp INT8 QK + FP8 PV (`Naive-PerWarp-INT8-Raw`)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Quantize raw `Q` and `K` directly to symmetric INT8 per warp and `V` to per-tensor FP8 E4M3 without mean subtraction.
- **`breaks_at`:** Six outlier channels in `K` push `max|K|` to **`47.422`** (`6.54×` wider than smoothed `7.251`) and `E[K^2]` to **`66.4169`** (`27.85×` higher than smoothed `2.3845`), starving all 122 non-outlier channels of INT8 levels. Attention output RMSE degrades **`5.92×`** (`0.049922` vs `0.008430`), and MaxAbs error blows up **`10.12×`** (`0.555321` vs `0.054850`).
- **`salvage`:** Per-warp INT8 Tensor Core GEMM kernel is completely reusable once `K_smooth = K - mean(K)` and `V_smooth = V - mean(V)` are applied upstream.
- **`closeness`:** Acceptable only on synthetic zero-mean isotropic Gaussian tensors with no channel DC bias.

## 2. Per-Tensor INT8 Quantization (`PerTensor-INT8-Raw`)
- **`kind`:** `known_barrier`
- **`strategy`:** Use a single scalar INT8 scale for the entire `Q` and `K` tensors to minimize scale-management overhead.
- **`breaks_at`:** A single outlier channel forces one coarse scale across all tokens and channels, pushing RMSE to **`0.051940`** (**`6.16×`** worse than `SageAttention2++`) and MaxAbs error to **`0.838090`** (**`15.28×`** worse).
- **`salvage`:** Single-scale folding into `exp2` works cleanly at per-warp granularity (`16` rows/warp) with zero extra memory traffic.
- **`closeness`:** Never competitive on transformer attention heads with LayerNorm/RoPE channel outliers.

## 3. Unsmoothed INT4 QK Quantization (`Naive-INT4-Raw`)
- **`kind`:** `regime_inversion`
- **`strategy`:** Drop `Q` and `K` to symmetric INT4 (`[-7, 7]`) per warp without smoothing or Hadamard rotation to chase `2×` Tensor Core throughput.
- **`breaks_at`:** With `max|K| = 47.422`, one INT4 step is `6.77`, collapsing non-outlier channels to `0` and blowing up output RMSE **`57.0×`** (`0.480298` vs `0.008430`), MaxAbs to **`2.884451`**, and dropping cosine similarity to **`0.988930`** (severe perplexity degradation).
- **`salvage`:** Sub-8-bit QK requires both mean-subtraction smoothing AND orthogonal/Hadamard rotation (e.g., SageAttention2/3 FP4 microscaling) to prevent catastrophic attention-map collapse.
- **`closeness`:** Unusable without rotation + blockwise FP4 microscaling.

## 4. Per-Tile Dequantize + Per-Tile Softmax Division (Non-Deferred Rescaling)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Dequantize every `INT32` `Q K^T` tile to `FP32` with separate `s_Q * s_K` and `1/sqrt(d)` multiplies, and normalize `P_tile` via per-tile vector division on every `K`-tile.
- **`breaks_at`:** At `N = 32,768` (`512` `K`-tiles, `d = 128`), executes **`6,459.228M`** non-MMA ALU/SFU ops per head instead of **`3,242.197M`** — wasting **`49.81%`** of non-MMA instructions and **`511` redundant vector divisions per row** (Lean 4 Theorems 8 and 10).
- **`salvage`:** Folding `s_Q * s_K * log2(e) / sqrt(d)` into `ex2.approx` and deferring division to a single epilogue pass is algebraically exact (`3.197e-14` FP64 max error, Lean 4 Theorem 7).
- **`closeness`:** Waste shrinks only at tiny sequence lengths (`N <= 64`, 1 K-tile).
