# Optimization Graveyard — Compounded BitNet TL1 + AWQ + RMSNorm Super-Kernel

This graveyard documents the failure modes observed when applying these optimizations naively or in isolation rather than as a properly calibrated, algebraically fused super-kernel.

## 1. Naive Unscaled Ternary Quantization Collapse After RMSNorm Absorption
- **Failure Mode:** Absorbing RMSNorm `gamma` into `W' = diag(gamma) @ W` and immediately applying BitNet b1.58 absmean ternary quantization without AWQ salient-channel scaling.
- **Why it collapses:** Real transformer layers with 50x activation outlier channels learn small compensating `gamma` values (`~0.05–0.10`) on those channels. After absorption, every weight in those rows of `W'` falls inside the ternary dead zone `(-0.5 * alpha, +0.5 * alpha)` and rounds to **zero**.
- **Verified measurement (`sim.py`):** **100.0%** of outlier-channel weights collapse to `0`, inflating outlier-channel output MSE by **5.40x** (`0.005869` vs `0.001087`) and total layer MSE by **1.82x**.
- **Fix:** Apply AWQ salient-channel equivalence scaling `s_k` calibrated to the ternary Lloyd-Max optimum (`0.652 * median(|W'|) / |W'_k|`) *before* quantization, restoring outlier zero-rate from `100.0%` to `46.1%` and slashing outlier MSE by **5.40x**.

## 2. Blindly Using INT4 AWQ Exponents (`s = ratio^0.5`) on Clipped Ternary Weights
- **Failure Mode:** Directly applying INT4-style AWQ scaling (`s_k = (act_mag / med)^0.5`) to absmean ternary quantization when `gamma` is uniform.
- **Why it backfires:** Unlike INT4 (`[-8, 7]`), 1.58-bit ternary has only **one** non-zero magnitude level `±alpha`. Scaling a channel up past `alpha` clips its weights at `±1`, shrinking the dequantized effective weight `±alpha / s_k` by `1 / s_k` and *increasing* MSE by `2.5x`.
- **Fix:** Calibrate `s_k` against the ternary Lloyd-Max threshold (`~0.652 * median(|W'|) / |W'_k|`) so salient channels land squarely on the ternary quantization grid without clipping.

## 3. Unfused Sequential RMSNorm + AWQ Scale HBM Round-Trips
- **Failure Mode:** Executing three separate memory-bound kernels: (1) RMSNorm reading/writing `(M, K)` activations to apply `gamma`, (2) AWQ reading/writing `(M, K)` activations to apply `s^{-1}`, and (3) GEMM reading activations a third time.
- **Why it wastes bandwidth:** Adds **2 extra full-tensor HBM read/write passes** (`2 * 2 * M * K` bytes) on memory-bandwidth-bound decode/prefill blocks.
- **Fix:** Fold `diag(s * gamma)` **offline** into `W''` before quantization and fuse `inv_rms * inv_s` into a single normalization pass — **0 extra HBM passes** and `< 1e-12` exact algebraic invariance prior to quantization.

## 4. Naive 1-Weight-at-a-Time Branching vs Paired TL1 9-Entry LUT
- **Failure Mode:** Decoding ternary weights one scalar at a time with `if w == 1: acc += x; elif w == -1: acc -= x`.
- **Why it stalls hardware:** Causes unpredictable data-dependent branch mispredictions on CPUs / warp divergence on GPUs and requires `K` sequential accumulation steps per output element.
- **Fix:** Pair adjacent weights `(w_{2p}, w_{2p+1}) in {-1, 0, 1}^2` bijectively into `Fin 9`, precompute the 9-entry LUT per activation pair with **0 multiplications**, and execute branchless `K / 2` LUT gathers + adds (halving inner accumulation steps while eliminating 100% of inner-loop weight multiplications).
