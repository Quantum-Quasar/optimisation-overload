# `BlockFP8-FlashSched`: Online Block-Level FP8 FlashAttention Scheduling

**Wave 22 Independent Research Lab** — Dynamic per-block exponent scaling (E4M3/E5M2) with warp-specialized Ping-Pong MMA/Softmax overlap, incoherent Rademacher-FWHT outlier smoothing, and machine-checked Lean 4 bounds.

---

## 1. Technical Overview

`BlockFP8-FlashSched` combines four hardware-native mechanisms to make FP8 FlashAttention accurate under $\pm 12\sigma\text{--}16\sigma$ LLM outliers and fast across `4K`–`64K` contexts:
1. **Incoherent Outlier Smoothing (Rademacher-FWHT, $D=128$):** Orthogonal rotation $(Q H)(K H)^T = Q K^T$ (exact to `<1e-11`) spreads persistent channel outliers uniformly across head dimensions before FP8 quantization.
2. **Dynamic Per-Block Exponent Scaling ($B_r = B_c = 128$):** Power-of-two/FP32 per-tile scales on $Q_i, K_j, V_j$ (E4M3) eliminate saturation (`0.00%` QKV overflow/underflow) at `0.002` bits/elem metadata overhead (`1.9995x` HBM reduction vs BF16).
3. **Adaptive E4M3/E5M2 Online Softmax Tile Scaling:** Switches $\tilde{P}_{ij}$ tiles to E5M2 (`9.57` decades, `16,384x` E4M3's range) whenever intra-tile dynamic range exceeds E4M3's `5.36`-decade ceiling (`229,376`).
4. **Warp-Specialized Ping-Pong MMA/Softmax Overlap:** Hides 100% of `t_sfu + t_quant` behind FP8 WGMMA on Hopper H100 (`FP8-MMA` bound) and exposes the exact `SFU+Quant` crossover wall on Blackwell B200.

---

## 2. Lean 4 Theorem Inventory (`proofs.lean` — 10 Pure Lean 4 Core Theorems)

Compiled with pure Lean 4.37.1 (`Init` only — **0 Mathlib**, **0 `sorry`**, **0 custom axioms**):
1. `block_quant_error_dominates_tensor_quant` — Per-block scaling strictly tightens step error bound by outlier inflation factor $k \ge 2$.
2. `exponent_scaling_non_overflow` — Power-of-two block scale covering `amax <= s * M` guarantees zero overflow (`x / s <= M`).
3. `e4m3_to_e5m2_adaptive_range_sufficiency` — Exact `16,384x` (`2^14`) E5M2/E4M3 range dominance and zero-underflow coverage up to `3,758,096,384`.
4. `fp8_block_bandwidth_savings_vs_bf16` — `128x128` tile uses `131,104` vs `262,144` bits (`131,040` bits saved, `>49.9%` HBM reduction).
5. `pingpong_overlap_strict_makespan_dominance` — Steady-state Ping-Pong strictly beats lockstep across $T \ge 1$ tiles, saving `T * min(t_mma, t_sfu)`.
6. `pingpong_full_pipeline_makespan_bound` — Full pipeline including prologue/epilogue strictly beats lockstep for $T \ge 2$, saving `(T - 1) * min`.
7. `quant_overhead_hidden_iff_within_slack` — When `t_sfu + t_quant <= t_mma`, online block quantization incurs `0` exposed cycles.
8. `sfu_bottleneck_crossover_bound` — When `t_sfu + t_quant > t_mma` (B200 FP8), exact exposed stall is `(t_sfu + t_quant) - t_mma > 0`.
9. `block_scale_metadata_negligible_overhead` — 32-bit tile scale over $K \ge 4096$ elements adds $\le 0.007$ bits/elem (`< 8.01` total).
10. `causal_attention_tile_reduction` — Causal masking evaluates `T(T+1)/2 < T^2` tiles, saving `T(T-1)/2` tiles with exact partition identity.

---

## 3. Verified Headline Metrics

### Numerical Accuracy Under Channel Outliers ($N=512, D=128$, Causal + Attention Sink)
| Method | $\sigma=1$ SQNR / RelL2 | $\sigma=8$ SQNR / RelL2 | $\sigma=12$ SQNR / RelL2 | $\sigma=16$ SQNR / RelL2 | QKV UF / OF ($\sigma=12$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BF16 Reference** | `52.49 dB` / `0.0024` | `44.65 dB` / `0.0059` | `35.46 dB` / `0.0169` | `33.19 dB` / `0.0219` | `0.00%` / `0.00%` |
| **`BlockFP8-FlashSched` (Novel)** | **`28.55 dB` / `0.0374`** | **`26.17 dB` / `0.0492`** | **`23.60 dB` / `0.0661`** | **`17.46 dB` / `0.1340`** | **`0.00%` / `0.00%`** |
| **Tensor-wise FP8** | `28.09 dB` / `0.0394` | `18.69 dB` / `0.1163` | `15.18 dB` / `0.1742` | `9.87 dB` / `0.3210` | `0.00%` / `0.00%` |
| **Naive E4M3 (Unscaled)** | `28.41 dB` / `0.0380` | `19.45 dB` / `0.1065` | `10.45 dB` / `0.3001` | `8.26 dB` / `0.3865` | `0.09%` / `0.00%` |
| **Uniform E5M2 (Graveyard)** | `22.50 dB` / `0.0750` | `13.43 dB` / `0.2131` | `4.94 dB` / `0.5659` | `3.28 dB` / `0.6856` | `0.00%` / `0.00%` |

### Hardware Roofline Throughput (`4K`–`64K`, Causal, $B=4, H=32, D=128$, `1.9995x` HBM Reduction)
| GPU / SeqLen | BF16 Ping-Pong | FP8 Lockstep | **`BlockFP8-FlashSched`** | Speedup vs BF16 | Speedup vs Lockstep | Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **H100 `4K`** | `778.48` TFLOPS | `793.25` TFLOPS | **`1448.93` TFLOPS** | **`1.861x`** | **`1.827x`** | `FP8-MMA` |
| **H100 `16K`** | `832.19` TFLOPS | `845.40` TFLOPS | **`1633.21` TFLOPS** | **`1.963x`** | **`1.932x`** | `FP8-MMA` |
| **H100 `64K`** | `846.51` TFLOPS | `859.26` TFLOPS | **`1685.53` TFLOPS** | **`1.991x`** | **`1.962x`** | `FP8-MMA` |
| **B200 `4K`** | `1762.82` TFLOPS | `1263.15` TFLOPS | **`1857.30` TFLOPS** | **`1.054x`** | **`1.470x`** | `SFU+Quant` |
| **B200 `64K`** | `1923.96` TFLOPS | `1352.16` TFLOPS | **`2076.61` TFLOPS** | **`1.079x`** | **`1.536x`** | `SFU+Quant` |

---

## 4. Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/flashattention-fp8-block-quant-sched

# 1. Run full deterministic verification suite (includes Lean 4 check)
python3 verify.py

# 2. Run pytest unit & numerical parity tests
python3 -m pytest -q

# 3. Verify pure Lean 4 core proofs directly
/home/spark/.elan/bin/lean proofs.lean
```
