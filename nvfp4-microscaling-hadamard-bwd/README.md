# NVFP4 E2M1 Microscaling + Randomized Hadamard Backward Pass (`nvfp4-microscaling-hadamard-bwd`)

## Problem Statement
Low-precision FP4 backward passes ($dW = X dY$) suffer from two failure modes under heavy-tailed transformer activation outliers ($\pm 13\sigma$) and small gradient scales ($10^{-4}$):
1. Deterministic round-to-nearest (RTN) introduces non-vanishing gradient bias and zero-absorption of small coordinates.
2. MXFP4 power-of-2 UE8M0 scales (block=32) waste up to $2\times$ dynamic range ($4\times$ variance) and expose 31 normal channels to a single outlier.

## Algorithms Tested
- **Novel Algorithm 1 (`NVFP4-RHT16-SR-Bwd`):** Block-16 orthonormal randomized Hadamard transform $R = \frac{1}{4}H_{16}\text{diag}(\sigma)$ + FP8 E4M3 microscaling ($4.5$ bits/elem, $3.56\times$ vs BF16) + unbiased E2M1 stochastic rounding.
- **Novel Algorithm 2 (`DualScale-RHT-Adaptive-SR`):** Two-level FP32 global tensor scale + local block-16 FP8 E4M3 scale + RHT-16 + unbiased SR, eliminating FP8 E4M3 subnormal underflow on $10^{-4}$-scale gradients.
- **Dead End D1 (`Naive-NVFP4-RTN-Bwd`):** Block-16 NVFP4 with deterministic RTN and no Hadamard rotation.
- **Dead End D2 (`UE8M0-NoHadamard-SR-Bwd`):** Block-32 MXFP4 power-of-2 UE8M0 scales with SR and no Hadamard rotation.

## Headline Results (`outlier_sigma = 13.0`, $T = 64$ micro-batches)
| Method | Rel. Bias | Single-Step MSE | Accum-64 MSE | Bits/Elem |
| :--- | :---: | :---: | :---: | :---: |
| `NVFP4-RHT16-SR-Bwd` | **0.0286** | **71.41** | **1.1168** | 4.50 |
| `DualScale-RHT-Adaptive-SR` | **0.0273** | **71.12** | **1.0111** | 4.50 |
| `Naive-NVFP4-RTN-Bwd` (D1) | 0.1376 | 25.79 | 25.7892 | 4.50 |
| `UE8M0-NoHadamard-SR-Bwd` (D2) | 0.0355 | 130.96 | 1.7144 | 4.25 |

- **23.09x lower accumulated-64 MSE** and **4.81x lower bias** vs `Naive-NVFP4-RTN-Bwd`.
- **1.83x lower single-step MSE** vs `UE8M0-NoHadamard-SR-Bwd`.
- At `grad_scale = 1e-4`, `DualScale-RHT-Adaptive-SR` cuts bias from **0.5426** (single-level FP8 E4M3 underflow) to **0.0532** (**10.20x reduction**).

## Reproduction
```bash
/usr/bin/lean nvfp4-microscaling-hadamard-bwd/proofs.lean
python3 nvfp4-microscaling-hadamard-bwd/verify.py
pytest -q nvfp4-microscaling-hadamard-bwd/
```
