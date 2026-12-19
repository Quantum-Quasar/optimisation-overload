# Exact Taylor-Series Feature Caching & Spatiotemporal DiT Block-Skipping (`dit-video-cache-taylor-reuse/`)

Wave 30 research lab investigating **exact order-2 Newton/Taylor feature caching** and **depth-and-spatiotemporal DiT block-skipping with error-bounded drift reset** for 4K 60fps video diffusion inference.

## Problem Statement
Generating 1 second of 4K (`3840x2160`) 60fps video via a 40-block, 50-step Diffusion Transformer (DiT) requires ~`3,700 TFLOPs` (`3.083 s` at `1,200 TFLOP/s` effective FP8 throughput), missing the `< 1.0 s` real-time budget by `3.08x`. Naive static feature caching (`K=0`) suffers severe linear drift, while open-loop high-order extrapolation (`K=2`) diverges catastrophically across high-curvature denoising phase transitions.

## Pathways Tested
| Pathway | Verdict | FLOP Reduction | Trajectory Rel $L_2$ | PSNR (dB) | Est. 4K 60fps Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`TaylorCache-DriftGuard`** | `[PROMISING]` | `2.62x` (`61.85%` skip) | `0.004358` | `47.21 dB` | `1.176 s` |
| **`SpatioTemporal-BlockSkip-Scheduler`** | `[PROMISING]` | **`3.50x`** (`71.46%` skip) | **`0.001087`** | **`59.28 dB`** | **`0.880 s` (<1.0s)** |
| **`Naive-ZeroOrder-FeatureCache`** (`K=0, N=5`) | `[NOT PROMISING]` | `4.55x` | `0.091367` | `20.78 dB` | `0.678 s` |
| **`Blind-FixedStride-NoReset`** (`K=2, N=10`) | `[NOT PROMISING]` | `7.14x` | `0.625705` | `4.07 dB` | `0.432 s` |
| **`Uniform-AllLayer-BlockSkip`** (`K=2, N=6`) | `[NOT PROMISING]` | `4.55x` | `0.121878` | `18.28 dB` | `0.678 s` |

- **Exact Polynomial Parity (degree $\le 2$, non-uniform keyframes `0, 2, 5`):** Order-2 Newton/Taylor achieves `5.805e-16` max relative $L_2$ error (`< 1e-13` FP64 exact), vs `0.02060` (order-1) and `0.12555` (order-0).
- **Machine-Checked Lean 4.36.0 Core Proofs (`proofs.lean`):** 10 core theorems verified with `0` `sorry` and `0` custom axioms (`Init` only).

## Exact Reproduction Commands
```bash
/usr/bin/lean dit-video-cache-taylor-reuse/proofs.lean
python3 dit-video-cache-taylor-reuse/verify.py
pytest -q dit-video-cache-taylor-reuse/
```
