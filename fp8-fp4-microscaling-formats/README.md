# `fp8-fp4-microscaling-formats/`

Exact bit-level IEEE/OCP computer-arithmetic & rate-distortion laboratory comparing **FP8 (E4M3FN / E5M2)**, **OCP Microscaling (MXFP4 / MXFP6 E3M2 & E2M3 / MXFP8)**, and **NVIDIA Blackwell NVFP4** across dynamic range, block size, scale-format waste, outlier mitigation (optimal MSE clipping & Rademacher-FWHT), GEMM relative Frobenius error, and wide-dynamic-range backward gradients.

## Files
- `formats.py` — Bit-exact RTNE (ties-to-even) encoders, decoders, and exhaustive lookup tables for **FP4 E2M1** (16 codes), **FP6 E3M2** (64 codes), **FP6 E2M3** (64 codes), **FP8 E4M3FN** (256 codes), **FP8 E5M2** (256 codes), and **E8M0** (256 codes).
- `quantizers.py` — Per-tensor, per-channel, and DeepSeek-V3 tile-wise ($128\times 128$ / $1\times 128$) FP8 quantizers; OCP MX quantizers (`ceil` & `ocp_floor` E8M0 modes); Blackwell NVFP4 two-level quantizer (FP8-E4M3 block scales at $B=16$ + FP32 global scale); exact orthogonal Rademacher-FWHT pre-rotation; golden-section optimal MSE outlier clipping; exact effective-bits/element accounting.
- `distributions.py` — Deterministic generators for Gaussian $\mathcal{N}(0,1)$, unit-variance Laplace, heavy-tailed Student-$t$ ($\nu=3$), $\pm 12\sigma$ channel-outlier LLM activations, LLM weights, and 7-decade wide-dynamic-range backward gradients.
- `benchmark.py` — Reproduces all 6 experiments and writes `results.json`.
- `verify.py` & `tests/test_formats.py` — Fast (<3s) deterministic verification suite.
- `claim.json` — Machine-readable verification contract per `knowledge/SCHEMA.md`.

## Reproduce & Verify
```bash
python3 verify.py && python3 -m pytest -q
# Full 6-experiment benchmark (~10s):
python3 benchmark.py
```

## Key Verified Results (`128 × 1024` tensors, 4,096 $B=32$ blocks)

### 1. Format & Effective-Bits Comparison (SQNR in dB)
| Format | Eff. Bits/Elem | Gaussian | Laplace | Student-$t$ ($\nu=3$) | $\pm 12\sigma$ Outliers |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FP8 E4M3 (per-tensor) | 8.000 | 31.54 | 31.55 | 31.83 | 32.08 |
| FP8 E4M3 (DeepSeek $1\times 128$) | 8.250 | 31.77 | 32.08 | 33.13 | 33.97 |
| FP8 E5M2 (per-tensor) | 8.000 | 25.59 | 25.53 | 25.80 | 25.93 |
| MXFP8 E4M3 ($B=32$, E8M0) | 8.250 | 31.49 | 31.54 | 31.56 | 31.87 |
| MXFP8 E5M2 ($B=32$, E8M0) | 8.250 | 25.57 | 25.57 | 25.75 | 25.76 |
| **MXFP6 E2M3 ($B=32$, E8M0)** | **6.250** | **30.92** | **30.26** | **29.19** | **28.98** |
| MXFP6 E3M2 ($B=32$, E8M0) | 6.250 | 25.57 | 25.57 | 25.75 | 25.76 |
| **NVFP4 ($B=16$, FP8-E4M3 + FP32)** | **4.500** | **20.43** | **20.69** | **21.04** | **20.69** |
| MXFP4 ($B=32$, E8M0 `ceil`) | 4.250 | 18.72 | 17.54 | 16.29 | 14.39 |
| MXFP4 ($B=32$, E8M0 `ocp_floor`) | 4.250 | 18.77 | 18.01 | 16.87 | 17.36 |

### 2. NVFP4 vs. MXFP4 Exact Decomposition
- **Scale-format gain (FP8-E4M3 vs. E8M0 `ceil` at equal $B=32$):** `+1.12 dB` (Gaussian), `+2.19 dB` (Laplace), **`+3.27 dB` (Student-$t$ $\nu=3$)**, **`+3.99 dB` ($\pm 12\sigma$ outliers)**.
  - *Mechanism:* On Gaussian, FP4's logarithmic normal range absorbs part of E8M0's power-of-two shift; on heavy-tailed/outlier blocks, E8M0's up-to-$2\times$ bin waste shoves the bulk into E2M1's subnormal/zero dead-zone (`|v| < 0.5`), realizing the full analytical $10\log_{10}(3/(2\ln 2)) = 3.35\text{ dB}$ (and up to `3.99 dB`) loss.
- **Block-size gain ($B=32 \to B=16$ under E4M3 scales):** `+0.59 dB` (Gaussian), `+0.96 dB` (Laplace), `+1.48 dB` (Student-$t$), `+2.31 dB` ($\pm 12\sigma$ outliers).
- **Total NVFP4 ($B=16$) over MXFP4 ($B=32$, `ceil`):** `+1.71 dB` (Gaussian) to **`+6.30 dB` ($\pm 12\sigma$ outliers)** at only `+0.25` eff bits/element (`4.50` vs. `4.25`).

### 3. Documented `[NOT PROMISING]` Dead Ends
1. **E8M0 power-of-two scale waste:** Loses `2.19–3.99 dB` on heavy-tailed/outlier tensors vs. FP8-E4M3 scales at equal block size $B=32$.
2. **Unrotated/unclipped MXFP4 under $\pm 12\sigma$ outliers:** Collapses to `14.39 dB` SQNR and `21.99%` GEMM relative Frobenius error; Rademacher-FWHT ($B=32$) recovers `+4.85 dB` (`19.24 dB`) and cuts GEMM error to `15.59%`.
3. **Ultra-small $B=8$ with E8M0 (`5.00` eff bits, `25%` metadata overhead):** Strictly Pareto-dominated by NVFP4 $B=16$ (`4.50` eff bits, `20.43 dB` vs. `19.14 dB`, `4.54` vs. `3.83 dB/bit`) and loses by `1.12 dB/bit` to MXFP6-E2M3 $B=32$ (`6.25` eff bits, `30.92 dB`, `4.95 dB/bit`).
4. **Wide-dynamic-range backward gradients in FP8 E4M3 (per-tensor / $128\times 128$ tile) or NVFP4 ($B=16$):** Per-tensor FP8 E4M3 suffers `35.39%` total / `63.33%` small-row underflow collapse; **NVFP4 also suffers `30.57%` total / `49.63%` small-row underflow** because its E4M3 block scale itself only spans `5.36` decades ($448 / 2^{-9}$), whereas FP8 E5M2 (`0.01%` UF) and E8M0-scaled MXFP8 (`0.00%` UF) preserve full gradient dynamic range.
