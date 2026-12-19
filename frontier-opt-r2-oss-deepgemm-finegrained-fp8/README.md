# DeepGEMM Fine-Grained 1×128 × 128×128 Block-Scaled FP8 GEMM with Two-Level Accumulator Promotion

**Phase 2 — Frontier Algorithmic Optimization (Round 2, OSS Extraction)** — Extracted from [`deepseek-ai/DeepGEMM`](https://github.com/deepseek-ai/DeepGEMM) (`deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh`, lines 56, 254, 309–345).

## Extracted Mechanism (`deepseek-ai/DeepGEMM`)
Hopper SM90 FP8 Tensor Cores (`wgmma`) execute at `1,979 TFLOP/s` but accumulate internally at ~14-bit significand precision, while FP32 CUDA cores peak at only `67 TFLOP/s`. DeepGEMM resolves both the outlier dynamic-range problem and the Hopper accumulator-precision / dequantization-bottleneck dilemma via two coupled mechanisms:
1. **Fine-Grained `1×128` (A) × `128×128` (B) Block Scaling** (`DG_STATIC_ASSERT(BLOCK_K == 128)`): Isolates emergent LLM activation outliers to 128-element groups at `3.125%` activation scale metadata and `0.0244%` weight scale metadata (`1.575%` combined on square GEMMs).
2. **Two-Level Accumulator Promotion** (`accum` -> `final_accum`): Executes 4 back-to-back `WGMMA::K = 32` instructions across `BLOCK_K = 128` with **zero** inner-loop dequantization, then promotes once per 128 elements into IEEE-754 FP32 `final_accum` via a single fused scale multiply `final_accum += (s_A * s_B) * accum` — cutting scale-multiply ops by **`128×`** while draining 14-bit WGMMA drift every 128 elements.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
Verified via `/home/spark/.elan/bin/lean proofs.lean` (**11 pure `Init` theorems** including helper, zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `int_scale_pair_factor` — Exact integer identity `(s_a * a) * (s_b * b) = (s_a * s_b) * (a * b)`.
2. `block_dot_scale_factoring` — Exact algebraic factoring `dequantDot s_a s_b xs ys = (s_a * s_b) * rawDot xs ys`.
3. `two_level_accum_exactness` — Inductive equivalence of two-level block promotion and flat per-element dequantized accumulation over arbitrary K-block sequences.
4. `two_level_accum_zero_base` — Zero-initialized (`final_accum = {0}`) two-level accumulation exactness.
5. `scale_op_reduction_exact` — Exact `K_b`-fold scale-op reduction `M * N * (num_blocks * K_b) = K_b * (M * N * num_blocks)` (`128×` for `K_b = 128`).
6. `scale_op_strict_reduction` — Strict scale-op reduction for any non-empty GEMM with `K_b >= 2`.
7. `fine_grained_outlier_range_strictly_smaller` — Dynamic-range isolation under external tensor outliers.
8. `scale_metadata_overhead_exact` — Exact `1/32` (`3.125%`) activation and `1/4096` (`0.0244%`) weight FP32 scale metadata ratios.
9. `wgmma_inner_iters_exact` — Exact `128 / 32 = 4` Hopper WGMMA iterations per promotion step.
10. `promotion_latency_hidden` — Zero critical-path stall (`max T_mma T_prom = T_mma`) when `T_prom <= T_mma`.
11. `per_element_dequant_bottlenecks_mma` — Inner-loop dequantization strictly bottlenecks MMA whenever `K_b * c_deq > T_mma`.

## Verified Quantitative Results (`sim.py`)
Accuracy measured on `256×256×2048` with emergent LLM outliers (past E4M3's `229,376:1` FTZ cliff); H100 SXM Tensor Core utilization modeled on `4096×4096×4096`.

| Method | Rel-L2 Error | SNR (dB) | Scale Ops (`256×256×2048`) | H100 TFLOP/s | TC Util % | Scale Meta % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact-FP64 | 0.00000 | inf | 0 | 58.0 | 2.93% | 0.000% |
| Naive-PerTensor-FP8 | 0.10117 | 19.90 | 65,536 | 1,591.0 | 80.39% | 0.000% |
| PerElement-Dequant-FP8 | 0.02786 | 31.10 | 134,217,728 | 42.4 | 2.14% | 1.575% |
| **DeepGEMM-1x128-TwoLevel** | **0.02785** | **31.10** | **1,048,576** (`128×` ↓) | **1,552.9** | **78.47%** | **1.575%** |

- **vs Naive Per-Tensor FP8**: **`3.63×` lower relative L2 error** (`0.02785` vs `0.10117`) and **`+11.20 dB` SNR** (`31.10 dB` vs `19.90 dB`).
- **vs Per-Element Dequant FP8**: Exact **`128×`** scale-op reduction (`134.2M -> 1.05M`), matching SNR (`31.10 dB` vs `31.10 dB`) while delivering **`36.6×` higher H100 throughput** (`1,552.9` vs `42.4 TFLOP/s`, `78.47%` vs `2.14%` TC utilization).
- **Two-Level FP32 Promotion Isolation (`G3`)**: Eliminates Hopper 14-bit WGMMA truncation drift on exact power-of-2 cancellation (`rel_l2: 0.00893 -> 0.00000`, `SNR: 40.98 dB -> 143.33 dB`).

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
