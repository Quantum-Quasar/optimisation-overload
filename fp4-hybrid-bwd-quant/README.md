# `fp4-hybrid-bwd-quant` — Hardware-Native Sub-4-Bit FP4 + Hybrid E4M3/E5M2 Micro-Exponent Backward-Gradient Training

**Wave 15 · 2027+ Frontier #1** (`Sec 4.5` / `Sec 5.2.1` / `Guardrail C9`)

## Problem Statement

Prior repository labs (`mxfp4-hadamard-training/`, `fp8-fp4-microscaling-formats/`) established two coupled bottlenecks in sub-4-bit FP4 training:
1. **Guardrail C9 Backward-Gradient Underflow Cliff (`30.6%–35.4%` underflow):** Uniform E4M3FN micro-exponents (NVFP4, 4.50 bits/elem) have only a `5.36`-decade (`229,376x`) scale span. On heavy-tailed backward gradients spanning `10^-7` to `10^2` (`9` decades), small-magnitude gradient blocks underflow identically to zero.
2. **BF16 Validation Loss Gap (`+0.34%` to `+1.41%`):** Switching to OCP MXFP4 (E8M0 power-of-two scales, 4.25 bits/elem) eliminates underflow but sacrifices 3 mantissa bits, inflating `ceil`-rounded scales by up to `2x` (`+3.35 dB` average waste) and increasing stochastic-rounding (SR) variance by up to `4x`.

## Novel Research-Grade Algorithms

1. **`SignBit-HyScale-FP4` (Zero-Overhead Sign-Bit-Stolen Hybrid UE4M3/UE5M2 Micro-Exponents):**
   - Block scales $s_b \ge 0$ are strictly non-negative, leaving MSB **bit 7** unused in 8-bit FP8 scales.
   - `bit7 = 0` decodes bits `[6:0]` as **UE4M3** (3 mantissa bits, `[2^-9, 448.0]`, 127 finite codes); `bit7 = 1` decodes bits `[6:0]` as **UE5M2** (2 mantissa bits, `[2^-16, 57344.0]`, 124 finite codes).
   - **Exact hardware bit budget:** `4.50` bits/elem at $B=16$ (identical to NVFP4) and `4.25` bits/elem at $B=32$ (identical to MXFP4) — **zero extra bits**.
2. **`DynaBias-HyScale + Dual-Axis Hadamard + Variance-Optimal SR (VO-SR)`:**
   - **DynaBias** selects the per-tensor exponent-bias anchor to maximize UE4M3 residency on high-energy blocks while shifting the anchor dynamically whenever block spread exceeds `4.46` decades, guaranteeing **0.00% underflow and 0.00% overflow up to 9.575 decades** (`3.758e9x` scale span, `10.65` decades with FP4's `12x` internal range).
   - **Dual-Axis Rademacher-Hadamard** disperses `±12σ` channel outliers with `<1.78e-15` exact 2D parity.
   - **`ceil`-scaled VO-SR** guarantees zero clipping (`|x|/s <= 6`), exact mathematical unbiasedness ($\mathbb{E}[Q_{\text{SR}}(x)] = x$), strict variance optimality among all unbiased 2-point quantizers, and **`3.16x` (UE4M3) / `2.56x` (UE5M2)** worst-case SR variance reduction over E8M0.

## Headline Quantitative Results

### 1. Synthetic Adversarial Gradient & Activation Suite (`128 × 256`)

| Method | Bits/Elem | 9-Dec Grad SQNR | Small-Row SQNR (`10^-7..10^-3.4`) | 9-Dec Scale Underflow | 9-Dec Scale Overflow | Dense Gaussian SQNR | `±12σ` Outlier SQNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DynaBias-HyScale B16 + Had (Novel)** | **4.50** | 18.83 dB | **20.03 dB** | **0.00%** | **0.00%** | **19.94 dB** (100% E4M3) | **19.44 dB** |
| **DynaBias-HyScale B32 + Had (Novel)** | **4.25** | 18.81 dB | **19.72 dB** | **0.00%** | **0.00%** | — | **19.42 dB** |
| MXFP4 E8M0 B32 + Had (Baseline) | 4.25 | 18.66 dB | 18.53 dB | 0.00% | 0.00% | 18.78 dB | 19.71 dB |
| NVFP4 E4M3 B16 (Dead End — C9) | 4.50 | 20.37 dB | **1.51 dB** | **42.63%** | 0.00% | 20.43 dB | — |
| NVFP4 + `1e3` Loss Scale (Dead End) | 4.50 | **0.04 dB** | 20.62 dB | **8.79%** | **31.69%** | — | — |
| Uniform E5M2 B16 (Mixed / Dense DE) | 4.50 | 18.97 dB | 19.15 dB | 0.00% | 0.00% | **18.98 dB** (`-0.96 dB`) | — |
| Unrotated MXFP4 B32 (Dead End) | 4.25 | — | — | — | — | — | **14.62 dB** (`-4.80 dB`) |

*Exact `breaks_at` verification:* On an **11-decade** gradient tensor (`10^-9` to `10^2`, exceeding the proven `9.575`-decade ceiling), `DynaBias-HyScale B16` exhibits **15.48% scale underflow**, confirming the exact theoretical boundary where E8M0 fallback is required.

### 2. End-to-End 160-Step Pre-LN Residual Transformer-MLP Training (`±12σ` channels + 7-decade weighted gradients)

| Pathway | Bits/Elem | Final Val Loss | Delta vs BF16 | Mean Bwd Scale Underflow | Mean Bwd Scale Overflow | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 Reference | 16.00 | 0.041241 | +0.00% | 0.00% | 0.00% | Baseline |
| **DynaBias-HyScale B16 + Had + SR** | **4.50** | **0.041191** | **-0.12%** | **0.00%** | **0.00%** | **PROMISING** |
| **DynaBias-HyScale B32 + Had + SR** | **4.25** | **0.041120** | **-0.29%** | **0.00%** | **0.00%** | **PROMISING** |
| MXFP4 E8M0 B32 + Had + SR | 4.25 | 0.041823 | +1.41% | 0.00% | 0.00% | Baseline |
| NVFP4 E4M3 B16 + Had + SR | 4.50 | 0.041453 | +0.51% | 7.88% | 0.00% | NOT PROMISING (C9) |
| Dead End: NVFP4 + `1e3` Loss Scale | 4.50 | 0.047273 | +14.63% | 0.00% | 100.00% | NOT PROMISING |
| Dead End: Unrotated FP4 Backward | 4.50 | 0.042986 | +4.23% | 0.00% | 0.00% | NOT PROMISING |
| Dead End: Uniform E5M2 Dense Fwd | 4.50 | 0.041207 | -0.08% | 0.00% | 0.00% | MIXED (`-0.96 dB` dense) |

## Machine-Checked Lean 4 Proofs

`fp4-hybrid-bwd-quant/proofs.lean` formalizes **8 theorems (10 declarations)** in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms). See `PROOFS.md` for full analytical derivations.

## Exact Reproduction Commands

```bash
/usr/bin/lean fp4-hybrid-bwd-quant/proofs.lean
python3 fp4-hybrid-bwd-quant/verify.py
pytest -q fp4-hybrid-bwd-quant/tests
```
