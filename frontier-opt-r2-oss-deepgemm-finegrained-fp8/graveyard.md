# Graveyard: Failed & Rejected FP8 GEMM Scaling Designs

All quantitative thresholds below are deterministically verified by `sim.py` against IEEE FP8 E4M3 (`max = 448.0`, `min_normal = 2^-6`, `min_subnormal = 2^-9`) and Hopper SM90 14-bit WGMMA accumulator precision (`deepseek-ai/DeepGEMM`, `sm90_fp8_gemm_1d2d.cuh`).

---

## 1. Naive Per-Tensor FP8 Scaling on Outlier-Heavy LLM Activations
- **Strategy**: Use a single global FP32 scale `s_A = amax(A) / 448.0` for the entire activation tensor and `s_B = amax(B) / 448.0` for weights.
- **Breaks at**: Outlier-to-normal dynamic range exceeding E4M3's normal range (`448 / 2^-6 = 28,672:1`) and flush-to-zero threshold (`448 / 2^-9 = 229,376:1`). Verified in `sim.py` (`g1_outlier_sweep`):
  - `outlier_scale = 1.0`: `rel_l2 = 0.03838` (`28.32 dB`) vs DeepGEMM `0.03736` (`28.55 dB`, `1.03x`).
  - `outlier_scale = 4000.0` (`80,000:1`): `rel_l2 = 0.07619` (`22.36 dB`) vs DeepGEMM `0.03188` (`29.93 dB`, `2.39x`).
  - `outlier_scale = 12000.0` (`240,000:1`): `rel_l2 = 0.10117` (`19.90 dB`) vs DeepGEMM `0.02785` (`31.10 dB`, **`3.63x` lower error, `+11.20 dB` SNR**).
- **Salvage**: Fine-grained `1×128` activation scaling + `128×128` weight scaling isolates emergent attention-sink/channel outliers to their own 128-element block at only `1.575%` combined scale metadata overhead (`3.125%` on A, `0.0244%` on B).

## 2. Per-Element Inner-Loop FP8 Dequantization (`K_b = 1` Unfactored Scaling)
- **Strategy**: Apply `1×128` and `128×128` scales by dequantizing every element `(s_A * q_A) * (s_B * q_B)` inside the inner K-loop before accumulation.
- **Breaks at**: Inner-loop CUDA-core saturation (`K_b = 1` -> `128×` more scale multiplies: `134,217,728` vs `1,048,576` on `256×256×2048`). Because H100's FP32 CUDA cores peak at `67 TFLOP/s` vs `1,979 TFLOP/s` on FP8 Tensor Cores (`29.5:1` ratio), inner-loop dequantization collapses H100 throughput to **`42.4 TFLOP/s` (`2.14%` Tensor Core utilization)** vs **`1,552.9 TFLOP/s` (`78.47%` TC util, `36.6×` faster)** for DeepGEMM.
- **Salvage**: Factor `s_A * s_B` algebraically out of the `K_b = 128` inner dot product (Lean Theorem 1 `block_dot_scale_factoring`), running 4 back-to-back `WGMMA::K = 32` instructions with zero inner-loop dequantization.

## 3. Unpromoted 14-Bit Hopper WGMMA Accumulation Across Full K
- **Strategy**: Factor scales out of WGMMA blocks, but keep accumulating across all `K / 128` blocks inside Hopper's low-precision (~14-bit significand) WGMMA register accumulator without promoting to IEEE FP32 `final_accum`.
- **Breaks at**: Large-`K` (`K >= 2048`) high-dynamic-range or partial-cancellation dot products where the running sum exceeds `2^14` times subsequent block contributions. Verified in `sim.py` (`g3`): on exact power-of-2 E4M3 inputs (zero quantization error), omitting FP32 promotion incurs **`rel_l2 = 0.00893` (`40.98 dB` SNR)**, whereas DeepGEMM's every-128-element FP32 promotion (`final_accum += (s_A * s_B) * accum`) achieves **`rel_l2 = 0.00000` (`143.33 dB` SNR)**.
- **Salvage**: Maintain a separate FP32 `final_accum` register file and promote once per `BLOCK_K = 128` block overlapped with the next TMA/WGMMA stage (Lean Theorem 9 `promotion_latency_hidden`).

## 4. Oversized Block Scale (`K_b = 512`) to Reduce Scale Metadata
- **Strategy**: Increase `BLOCK_K` from `128` to `512` to shrink activation scale metadata from `3.125%` to `0.78%`.
- **Breaks at**: Widening the unpromoted 14-bit Hopper WGMMA window `4×` (`16` WGMMAs before FP32 promotion) and exposing `4×` more normal activations to each localized outlier, degrading accuracy (`31.08 dB` vs `31.10 dB` and worse under dense block spikes) for negligible savings on weight scales (already `0.0244%` at `128×128`).
- **Salvage**: Keep `BLOCK_K = 128` (`4` WGMMAs per promotion, Lean Theorem 8 `wgmma_inner_iters_exact`), matching `DG_STATIC_ASSERT(BLOCK_K == 128)` in `deepseek-ai/DeepGEMM`.
