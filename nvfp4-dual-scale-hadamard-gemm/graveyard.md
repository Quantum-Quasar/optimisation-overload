# Graveyard: Rejected & Failed FP4 GEMM Designs

Every rejected design below was implemented and evaluated in `sim.py` against `NVFP4-DualHadamard` (`128x512 @ 512x256` deterministic GEMMs, seed `42`).

---

## 1. `[NOT PROMISING]` Naive Per-Tensor FP4-E2M1 (`Naive-FP4`)
- **Design**: Single FP32 per-tensor scale `s = max(|X|) / 6.0` with no block micro-scaling and no outlier rotation (`4.00` bits/elem).
- **Failure Mode (`breaks_at`)**: Breaks catastrophically whenever tensor kurtosis rises (`Student-t(df=3)` or `±12σ..±20σ` outliers). A single extreme value anywhere in a `128x512` tile forces the entire tensor onto a coarse grid where bulk `N(0, 1)` activations round to `0.0` (E2M1 min nonzero level is `0.5`).
- **Verified Quantitative Evidence**:
  - `student_t3`: **`4.60 dB`** SNR (`rel-L2 = 0.5889`) vs `NVFP4-DualHadamard` **`17.29 dB`** (`-12.69 dB` collapse).
  - `outlier_20sigma_cross`: **`5.87 dB`** SNR (`rel-L2 = 0.5088`) vs `NVFP4-DualHadamard` **`11.34 dB`** (`-5.47 dB`).

---

## 2. `[NOT PROMISING]` Unrotated Block-16 NVFP4 (`NVFP4-Unrotated`)
- **Design**: Two-level FP32 + block-16 E4M3 micro-scaling, but **without** Rademacher Hadamard rotation (`H64`).
- **Failure Mode (`breaks_at`)**: Breaks under unaligned cross-operand channel outliers (`>= ±12σ`) sharing a block-16 group. An activation outlier in column `c0` inflates `X`'s block-16 scale by `12x..20x`, wiping out `X[c1]` where `W[c1]` carries a large weight; symmetrically, `W[c1]` inflates `W`'s block-16 scale and wipes out `W[c0]` where `X[c0]` is large.
- **Verified Quantitative Evidence**:
  - `outlier_12sigma_cross`: **`11.04 dB`** SNR vs `NVFP4-DualHadamard` **`14.40 dB`** (`-3.36 dB` loss).
  - `outlier_20sigma_cross`: **`6.38 dB`** SNR vs `NVFP4-DualHadamard` **`11.34 dB`** (`-4.96 dB` loss; `L_inf` flattening `1.00x` vs `3.18x`).

---

## 3. `[NOT PROMISING]` Single-Level E4M3 Micro-Scaling Without FP32 Tensor Scale (`NVFP4-SingleScale`)
- **Design**: Block-16 E4M3 micro-scales applied directly to raw activations without a second-level FP32 tensor scale (`s_tensor`).
- **Failure Mode (`breaks_at`)**: Hard representational ceiling at `FP8_E4M3_MAX * FP4_E2M1_MAX = 448 * 6 = 2,688` (formally proved in `proofs.lean`, Theorem 9: `single_level_e4m3_overflow_cliff`). Any activation tensor with `amax > 2,688` (common in pre-norm residual streams or high-scale attention logits) silently saturates and clips every block scale at `448.0`.
- **Verified Quantitative Evidence**:
  - `extreme_scale_6000` (`X_std = 2000`): **`11.07 dB`** SNR (`rel-L2 = 0.2794`) vs two-level `NVFP4-DualHadamard` **`17.54 dB`** (`rel-L2 = 0.1327`, `-6.47 dB` degradation).

---

## 4. `[NOT PROMISING]` OCP MXFP4 with Power-of-2 E8M0 Block-32 Scales (`MXFP4-E8M0`)
- **Design**: Block-32 FP4-E2M1 with 8-bit power-of-2-only `E8M0` scales (`4.25` bits/elem, zero mantissa bits).
- **Failure Mode (`breaks_at`)**: Two compounding defects:
  1. **Power-of-2 sawtooth waste** (proved in `proofs.lean`, Theorem 6: `e8m0_sawtooth_scale_waste_bound`): whenever a block's `amax / 6` sits just above a power of 2 (e.g., `1.05x`), `E8M0` must jump to `2.0x`, wasting nearly half (`~47.5%`) of the already-tiny 4-bit E2M1 grid.
  2. **Coarser block-32 outlier radius**: a single outlier contaminates 31 neighbors instead of 15, and without Hadamard rotation cross-operand outliers collapse SNR.
- **Verified Quantitative Evidence**:
  - Scale-phase ripple at `phase = 1.05x`: `MXFP4-E8M0` drops **`-1.55 dB`** (`19.87 -> 18.32 dB`), trailing `NVFP4-E4M3` (`20.42 dB`, phase-flat) by **`-2.10 dB`**.
  - `outlier_12sigma_cross`: **`9.07 dB`** (`rel-L2 = 0.3519`, **`-5.33 dB`** vs `NVFP4-DualHadamard`).
  - `outlier_20sigma_cross`: **`3.36 dB`** (`rel-L2 = 0.6793`, **`-7.98 dB`** vs `NVFP4-DualHadamard`).
