# 8-Bit Blockwise Dynamic-Exponent AdamW Optimizer State Quantization & Drift Bounds

## Problem Statement
FP32 AdamW requires `8 bytes/param` for momentum ($m_t$) and second-moment ($v_t$) states (`560 GB` on a 70B model). Naive 8-bit quantization (per-tensor linear INT8 or unscaled fixed-exponent FP8) suffers catastrophic underflow of $v_t \to 0$ under heavy-tailed $\pm 25\sigma$ Transformer gradient outliers, causing step-size explosions and training divergence.

## Pathways Tested
- **Novel A1 (`Blockwise-DynamicTree-8Bit-AdamW`)**: Independent blockwise absmax scaling ($B=256$) + 256-level log-spaced dynamic-exponent codebook. Cuts optimizer HBM by `3.94x` (`142.19 GB` vs `560.0 GB` on 70B), reduces normal-block outlier quantization error by `36.7x` vs global INT8, and prevents divergence (`mean_update_drift = 0.00525`).
- **Novel A2 (`Stochastic-Floor-Blockwise-8Bit-AdamW`)**: Adds unbiased stochastic rounding and a positive $v_t$ floor (`1e-16`) to prevent intra-block $v_t$ zeroing inside outlier blocks. Achieves `mean_update_drift = 0.000812` (`6.5x` tighter than A1, `24,300x` tighter than D1) and final loss `0.000493` vs FP32 `0.000422` at `3.94x` HBM compression.
- **Dead End D1 (`Global-PerTensor-Linear-Int8`)**: Single global absmax scale causes `36.7x` worse normal-block error and catastrophic divergence (`final_loss = 123,640.46`, `mean_update_drift = 19.75`).
- **Dead End D2 (`Unscaled-FixedRange-FP8-State`)**: Fixed-exponent FP8 E4M3 without blockwise scaling underflows small $v_t < 2^{-9}$ to zero, causing severe divergence (`final_loss = 222,356.35`, `mean_update_drift = 11.15`).
- **Dead End D3 (`FP32-Uncompressed-AdamW`)**: Exact reference (`final_loss = 0.000422`), but hits the `8 bytes/param` HBM hardware wall (`560 GB` for 70B).

## Headline Quantitative Results
| Pathway | Final Loss | Mean Update Drift | Bytes / Param | 70B Opt HBM | Compression | Diverged? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`A2_StochasticFloorBlockwise8Bit`** | `0.000493` | `0.000812` | `2.03125` | `142.19 GB` | `3.94x` | No |
| **`A1_BlockwiseDynamic8Bit`** | `0.066272` | `0.005247` | `2.03125` | `142.19 GB` | `3.94x` | No |
| **`D3_FP32Uncompressed` (Ref)** | `0.000422` | `0.000000` | `8.00000` | `560.00 GB` | `1.00x` | No (HBM wall) |
| **`D1_GlobalPerTensorInt8`** | `123640.46` | `19.748385` | `2.00000` | `140.00 GB` | `4.00x` | **YES** |
| **`D2_UnscaledFixedFP8`** | `222356.35` | `11.148803` | `2.00000` | `140.00 GB` | `4.00x` | **YES** |

## Reproduction
```bash
/usr/bin/lean adamw-8bit-blockwise-state-opt/proofs.lean
python3 adamw-8bit-blockwise-state-opt/verify.py
pytest -q adamw-8bit-blockwise-state-opt/
```
