# Non-Power-of-Two Weight Bit-Widths (`INT3` / `INT5` / `FP6-E3M2`): `SplitPlane-BitPack`, `WarpRecon-FP16/BF16`, and ALU/LDG Roofline

**Wave 19 (7-Loop Extension 2/7 — Arithmetic & Kernel Frontiers)** | **Audit Sections:** `Sec 5.2`, `Sec 5.2.1`

Prior labs (`trellis-rate-distortion/`, `fp8-fp4-microscaling-formats/`) established that 4-bit formats lose substantial accuracy on steep-spectrum or $\pm 12\sigma$ channel-outlier models while 8-bit formats waste $2\times$ HBM bandwidth during memory-bound decode. **3-bit (`INT3`), 5-bit (`INT5`), and 6-bit (`FP6-E3M2`)** occupy the Pareto sweet spot—yet because $3, 5, 6 \nmid 32$ and $3, 5, 6 \nmid 128$, naive contiguous bit-stream packing causes cross-word straddles, unaligned `LDG` stalls, and `2×–3×` ALU bottlenecks, while scalar Shared-Memory (SMEM) LUTs suffer severe bank-conflict serialization.

---

## Novel Algorithms

1. **`SplitPlane-BitPack` (`4+2`, `2+1`, `4+1`) + `WarpRecon-FP16/BF16` (`splitplane_dequant.py`):**
   - Decomposes every non-power-of-two width $b \in \{3, 5, 6\}$ into two power-of-two sub-planes ($6 = 4+2$, $3 = 2+1$, $5 = 4+1$), guaranteeing **100% 128-bit `LDG.128` coalescing** and **0 cross-word straddles** for any tile multiple of 128 weights.
   - **Zero-Branch / Zero-LUT Bias-Fusion Identity (machine-checked for all 64 FP6-E3M2 codes in `proofs.lean`):** Placing the `4`-bit sign+exponent plane and `2`-bit mantissa plane directly into `raw16 = ((h & 8) << 12) | ((h & 7) << 10) | (l << 8)` produces an exact IEEE-754 FP16 value equal to $\mathrm{FP6}(c) \cdot 2^{-12}$ for **all 64 codes including subnormals ($e=0$) and $\pm 0$** (and $\mathrm{FP6}(c) \cdot 2^{-124}$ in BF16). Fusing $2^{12}$ into the per-group FP16 scale eliminates subnormal fixups and LUTs completely (**2.0 ALU ops/weight**).
   - **Magic-Bias INT3/INT5:** OR-ing reconstructed 3-bit/5-bit codes into FP16 `0x6400` ($1024.0$, 1 ULP $= 1.0$) followed by a single fused `HFMA2` recovers exact signed `INT3` ($c-4$) and `INT5` ($c-16$) with 0.0 error.
   - **Hadamard-Group `Had-INT3`:** Pairing `SplitPlane (2+1)` with orthonormal FWHT-64 spreads $\pm 12\sigma$ channel outliers uniformly across groups (`+5.62 dB` SQNR recovery, `2.88×` lower KL divergence).
2. **`RooflineRD-Selector` (`roofline_selector.py`):**
   - Jointly models HBM3/HBM3e traffic, per-weight dequantization ALU throughput, and FP16 vs. native FP8 Tensor-Core compute on **H100-SXM5** (`3.35 TB/s`) and **B200-SXM** (`8.00 TB/s`), automatically routing $B < B^*_{\text{dequant}}$ to `SplitPlane` FP6/INT3 and $B \ge B^*_{\text{dequant}}$ to native FP8 Tensor Cores.

---

## Headline Quantitative Results

### 1. H100-SXM5 & B200-SXM Roofline (`8192×8192` GEMM, $B \in [1, 256]$)

| Kernel / Pathway | ALU ops/wt | H100 $B=1$ (µs / Bot / BW%) | H100 $B=64$ (µs) | H100 $B=256$ (µs) | B200 $B=1$ (µs / Bot / BW%) | B200 $B=64$ (µs) | B200 $B=256$ (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FP6 SplitPlane (4+2) + WarpRecon`** | **2.0** | **17.44** (HBM, 88.0%) | **18.14** | 56.04 (TC) | **7.30** (HBM, 88.0%) | **7.60** | 24.63 (TC) |
| **`INT3 SplitPlane (2+1) + WarpRecon`** | **2.0** | **8.90** (HBM, 88.0%) | **14.01** (TC) | 56.04 (TC) | **4.19** (ALU, 78.2%) | **6.16** (TC) | 24.63 (TC) |
| `FP8 Native W8A8 TC` (Baseline) | 0.0 | 23.13 (HBM, 88.0%) | 23.48 | **24.54** (HBM) | 9.68 (HBM, 88.0%) | 9.83 | **10.28** (HBM) |
| `FP6 Naive Contiguous` *(Dead End)* | 8.5 | 23.77 (ALU, 64.6%) | 23.77 | 56.04 (TC) | 17.83 (ALU, 36.1%) | 17.83 | 24.63 (TC) |
| `FP6 SMEM Scalar LUT` *(Dead End)* | 14.5 | 40.54 (ALU, 37.8%) | 40.54 | 56.04 (TC) | 30.41 (ALU, 21.1%) | 30.41 | 30.41 (ALU) |

- **Exact Batch Crossover vs. Native FP8 TC:** $B^*_{\text{dequant}} = 109$ on H100-SXM5, $B^*_{\text{dequant}} = 104$ on B200-SXM.

### 2. Quantization SQNR (dB) & 4-Layer Transformer Perplexity (`±12σ` Channel Outliers)

| Format | Eff. Bits | Gaussian SQNR | Student-$t$ ($\nu=3$) SQNR | $\pm 12\sigma$ Outlier SQNR | 4-Layer Transformer PPL | PPL Ratio vs FP16 | KL Div (nats) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP16` (Ref) | 16.000 | — | — | — | 42.898 | 1.000× | 0.00000 |
| `FP8-E4M3` | 8.125 | 31.81 dB | 33.08 dB | 35.08 dB | 42.963 | 1.002× | 0.00153 |
| **`FP6-E3M2 SplitPlane`** | **6.125** | **25.81 dB** | **27.06 dB** | **29.06 dB** | **43.180** | **1.007×** | **0.00656** |
| `INT5 SplitPlane` | 5.125 | 25.27 dB | 18.88 dB | 15.91 dB | 48.153 | 1.123× | 0.11556 |
| `NVFP4 (B=16)` | 4.500 | 20.43 dB | 20.90 dB | 20.56 dB | 44.702 | 1.042× | 0.04119 |
| `MXFP4 (B=32)` | 4.250 | 18.77 dB | 16.43 dB | 14.86 dB | 49.482 | 1.153× | 0.14278 |
| `INT4 (G=128)` | 4.125 | 18.63 dB | 12.89 dB | 10.13 dB | 66.143 | 1.542× | 0.43299 |
| **`INT3 Had64 SplitPlane`** | **3.125** | **11.25 dB** | **11.64 dB** | **12.32 dB** | **56.758** | **1.323×** | **0.27997** |
| `INT3 Naive (No Had)` *(Dead End)* | 3.125 | 11.27 dB | 7.17 dB | 6.70 dB | 95.979 | 2.237× | 0.80531 |

*(Key insight: logarithmic `FP6-E3M2` naturally absorbs sparse $\pm 12\sigma$ outliers without Hadamard rotation—unrotated `29.06 dB` actually beats rotated `25.67 dB`—whereas uniform `INT3` requires FWHT-64 to avoid catastrophic `2.24×` PPL collapse.)*

---

## Reproduction & Verification

```bash
/usr/bin/lean fp6-int3-weight-dequant-lut/proofs.lean
python3 fp6-int3-weight-dequant-lut/verify.py
pytest -q fp6-int3-weight-dequant-lut/
```
