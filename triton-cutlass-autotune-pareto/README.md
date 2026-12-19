# `triton-cutlass-autotune-pareto`: Roofline-Guided Tile & Warpgroup Pruning (`RoofPrune-AutoTune`)

## Problem Statement

Triton and CUTLASS FP8/BF16 GEMM and FlashAttention-3 (FA3) kernels on Hopper (`H100-SXM5`) and Blackwell (`B200-SXM`) expose a multi-thousand-configuration Cartesian tuning space over tile dimensions `(BM, BN, BK)` / `(BQ, BKV)`, pipeline `num_stages`, consumer `num_warpgroups`, warp specialization, and `split_k` / `split_kv`.

- **Exhaustive brute-force grid search** compiles and benchmarks `1,920–4,320` configurations per shape (`7.5–28.6 minutes` per shape, `4.09 hours` across 12 shapes), wasting `24.2%–66.5%` of evaluations on SMEM/RF/TMEM-infeasible schedules.
- **Fixed default tile heuristics** (`BM=128, BN=128, BK=64, split_k=1` / `BQ=128, BKV=128, split_kv=1`) perform well on large square prefill (`91.9%–95.3%` peak) but collapse to **`12.6%–33.3%`** of peak (`3.00×–7.94×` slower) on skinny decode (`M=16`, `L_q=16`).
- **Unfiltered Random-K and Bayesian GP-UCB (`K=48`)** waste evaluations on infeasible hardware cliffs and non-smooth wave-quantization discontinuities, missing `>=98%` peak on `9–11/12` workloads (worst-case `48.0%` Random-K, `56.7%` GP-UCB).

## Novel Method: `RoofPrune-AutoTune`

`RoofPrune-AutoTune` replaces blind search with a three-stage analytical-then-empirical pipeline:

1. **Stage 1 — Exact Hardware Feasibility Filter (`0` GPU compiles):** Rejects configurations violating SMEM capacity (`<= 228 KB/SM`), per-thread register cap (`<= 255`), SM register file conservation (`<= 65,536 regs/SM`), Blackwell TMEM capacity (`<= 256 KB/SM`), warpgroup MMA minimum rows (`BM >= 16 * num_warpgroups`), or `num_stages > K_iters`.
2. **Stage 2 — Monotone 4D Roofline Pareto Front + $\epsilon$-Band Pruning:** Computes the exact Pareto front over `(compute_bound_tflops, mem_bound_tflops, eta_wave, eta_pad)` — provably retaining the global optimum under any monotone roofline utility — plus a compact `5%` analytical $\epsilon$-band to absorb `±2%` second-order microarchitectural effects (L2 swizzle, bank conflicts), bounding search-space reduction cleanly to **`10×–30×`**.
3. **Stage 3 — Empirical Microbenchmarking:** Compiles and benchmarks only the surviving `64–147` Pareto-pruned candidates to select the empirical argmax.

## Headline Quantitative Results (12 H100 & B200 Workloads, `seed=42`)

| GPU | Workload | Exh Peak (TF) | Exh Time (s) | Fixed % | Rand-48 % | GP-UCB-48 % | No-Wave % | **RoofPrune %** | **Reduction** | **Roof Time (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H100-SXM5 | `gemm_fp8_prefill_4k` | 1796.3 | 1533.8 | 93.3 | 95.3 | 96.0 | 100.0 | **100.0** | **30.0×** | **64.8** |
| H100-SXM5 | `gemm_fp8_decode_m16` | 75.6 | 1533.8 | 16.8 | 88.1 | 94.8 | 100.0 | **100.0** | **30.0×** | **64.8** |
| H100-SXM5 | `gemm_fp8_wavetail_h100` | 1406.5 | 1533.8 | 81.8 | 93.8 | 88.4 | 85.1 | **100.0** | **30.0×** | **64.8** |
| H100-SXM5 | `gemm_bf16_decode_m16` | 47.4 | 1425.0 | 33.3 | 94.6 | 98.2 | 100.0 | **100.0** | **30.0×** | **64.8** |
| B200-SXM | `gemm_fp8_prefill_8k` | 4219.7 | 1713.4 | 91.9 | 93.9 | 92.4 | 100.0 | **100.0** | **29.4×** | **70.6** |
| B200-SXM | `gemm_fp8_decode_m16` | 138.6 | 1713.4 | 17.6 | 97.7 | 98.6 | 99.1 | **100.0** | **30.0×** | **69.1** |
| B200-SXM | `gemm_bf16_wavetail_b200` | 1740.3 | 1572.7 | 76.0 | 99.4 | 85.0 | 89.1 | **100.0** | **30.0×** | **69.1** |
| B200-SXM | `gemm_bf16_prefill_ffn` | 2032.2 | 1572.7 | 95.3 | 89.6 | 91.4 | 100.0 | **100.0** | **30.0×** | **69.1** |
| H100-SXM5 | `fa3_fp8_prefill_4k` | 1348.8 | 518.9 | 50.4 | 48.0 | 56.7 | 100.0 | **100.0** | **30.0×** | **28.8** |
| H100-SXM5 | `fa3_bf16_decode_lq16` | 52.0 | 450.6 | 12.6 | 95.3 | 97.8 | 100.0 | **100.0** | **28.7×** | **30.1** |
| B200-SXM | `fa3_fp8_longctx_16k` | 3504.0 | 640.1 | 49.5 | 90.1 | 91.7 | 100.0 | **100.0** | **30.0×** | **30.7** |
| B200-SXM | `fa3_bf16_wavetail_b200` | 1030.5 | 515.9 | 60.0 | 74.3 | 99.5 | 88.7 | **100.0** | **30.0×** | **30.7** |

- **Aggregate Wall-Clock Autotuning Time:** `14,724.0s` (`4.09 h`) exhaustive $\to$ **`657.5s`** (`11.0 min`) `RoofPrune-AutoTune` (**`22.39×`** wall-clock speedup, **`28.7×–30.0×`** search-space reduction, **`100.0%`** of peak TFLOPS across all 12/12 shapes).

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

7 pure Lean 4 `Init` theorems (zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):
1. `pareto_pruning_soundness`: Dominated configs never beat their dominator under any monotone roofline utility.
2. `pareto_front_preserves_optimum`: The global maximum over a finite feasible space equals the maximum over its Pareto front.
3. `smem_capacity_feasibility_filter`: Monotonicity of GEMM SMEM usage in `stages` + exact `430,080 B > 233,472 B` (`+192 KB`) overflow proof.
4. `register_and_tmem_feasibility_bound`: Hopper `256×256` 2-WG spill (`304 > 255` regs/thread) vs Blackwell TMEM zero-spill (`65,536 ≤ 65,536` cells, `64 ≤ 255` RF regs).
5. `wave_quantization_efficiency_bound`: `nTiles ≤ waves * W`, and at `nTiles = W + 1` (`W ≥ 51`, covering H100 `133/132` and B200 `149/148`), `waves = 2` and efficiency drops strictly below `51%`.
6. `skinny_decode_row_waste_bound`: Exact `112/128 = 87.5%` wasted compute rows for fixed `BM=128` on skinny decode `M=16`.
7. `search_space_reduction_and_compile_speedup`: `r ≥ 10` space reduction guarantees `≥ r×` compile-time speedup and strictly positive savings.

## Exact Reproduction Commands

```bash
$HOME/.elan/bin/lean triton-cutlass-autotune-pareto/proofs.lean
python3 triton-cutlass-autotune-pareto/verify.py
python3 -m pytest triton-cutlass-autotune-pareto/
```
