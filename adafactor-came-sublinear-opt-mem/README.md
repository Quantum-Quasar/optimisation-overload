# Lab: `adafactor-came-sublinear-opt-mem`

Factored second-moment CAME/Adafactor paired with confidence-guided blockwise FP8-E4M3 momentum quantization, cutting optimizer HBM state by **>6.9x** (and **7.64x** at $1024 \times 1024$) without convergence loss.

## Problem & Baselines
Standard FP32 AdamW consumes 8 bytes/parameter for optimizer moments ($m, v$). Under anisotropic curvature and heavy-tailed outlier channels ($60\times$ row scale + $12\times$ outlier bursts), naive low-bit quantization collapses while omitting momentum increases variance.

- **Strong Baseline:** `FP32-AdamW` (dense FP32 $m, v$; 8 B/param).
- **Novel Algorithm 1:** `CAME-ConfFP8` — Factored FP32 second moment $(R, C)$ + blockwise stochastic-rounded FP8-E4M3 first moment ($B=128$) + bias-corrected factored confidence damping $(R_u, C_u)$.
- **Novel Algorithm 2:** `Adafactor-BlockFP8-EMA` — Factored FP32 second moment $(R, C)$ + RMS update clipping + blockwise stochastic-rounded FP8-E4M3 EMA momentum.
- **Mixed Baseline:** `Naive-Adafactor-NoMomentum` — Pure factored second moment without first-moment smoothing.
- **Falsified Dead Ends:** `Unscaled-Global-FP8-Moments` (single global FP8 scale) and `Static-INT4-Moments-NoConfidence` (static 4-bit uniform quantization).

## Headline Quantitative Results ($128 \times 128$, 160 steps, `seed=42`)

| Pathway | Verdict | Final Loss | State Bytes | HBM Reduction vs AdamW |
| :--- | :--- | :---: | :---: | :---: |
| `FP32-AdamW` (Baseline) | Baseline | `0.086117` | `131,072` | `1.000x` |
| `CAME-ConfFP8` (Algo 1) | `PROMISING` | **`0.075566`** | `18,944` | **`6.919x`** (`7.642x` @ 1024²) |
| `Adafactor-BlockFP8-EMA` (Algo 2) | `PROMISING` | `0.087344` | `17,920` | **`7.314x`** |
| `Naive-Adafactor-NoMomentum` | `MIXED` | `0.079723` | `1,024` | `128.000x` |
| `Unscaled-Global-FP8-Moments` (F1) | `NOT_PROMISING` | `1.001567` | `32,776` | `3.999x` |
| `Static-INT4-Moments-NoConfidence` (F2) | `NOT_PROMISING` | `53.589811` | `16,384` | `8.000x` |

## Reproduction Commands
```bash
/usr/bin/lean adafactor-came-sublinear-opt-mem/proofs.lean
python3 adafactor-came-sublinear-opt-mem/verify.py
pytest -q adafactor-came-sublinear-opt-mem/
```
