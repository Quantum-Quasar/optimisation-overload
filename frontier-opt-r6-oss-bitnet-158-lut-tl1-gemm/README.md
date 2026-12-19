# Frontier Algorithmic Extraction: `microsoft/BitNet` b1.58 TL1/TL2 Sign-Symmetry LUT Ternary GEMM

OSS algorithmic extraction, Lean 4 formalization, and exact NumPy verification of **BitNet b1.58 TL1/TL2 Sign-Symmetry Lookup-Table Ternary GEMM** distilled from **[microsoft/BitNet](https://github.com/microsoft/BitNet)** (`include/bitnet-lut-kernels.h` `three_lut_ctor` lines 101–151, `src/ggml-bitnet-lut.cpp`).

## Extracted Algorithmic Breakthroughs (Non-Settings)
1. **Zero-Multiplication Ternary GEMV**: Weights $w \in \{-1, 0, +1\}$ eliminate every hardware multiply instruction (`0` multiplies).
2. **Sign-Symmetry LUT Halving (`3^g -> (3^g - 1)/2`)**: Exploiting $-w \cdot x = -(w \cdot x)$ halves the precomputed activation sum table from `9 -> 4` non-zero entries (**TL1**, `g = 2`) and **`27 -> 13`** non-zero entries (**TL2**, `g = 3`), fitting all `13 + 1 = 14` entries inside a **single 16-byte AVX2 `pshufb` / ARM NEON `tbl` SIMD register** (`14 <= 16`), whereas `g = 4` (`41 > 16`) spills!
3. **`g`-Way Shared LUT Addition Reduction & Sub-2-Bit Packing**: Amortizing one-time per-group LUT construction over all `M` output rows cuts inner-loop additions by exact **`g`x** (`2.993x` total add reduction for TL2 at `4096 x 12288`) while packing 3 ternary weights into 5 bits (**`1.667` bits/weight**, **`9.60x`** HBM compression vs FP16).

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
11 pure Lean 4 `Init` theorems (**zero** `import Mathlib`, **zero** `sorry`, **zero** custom `axiom`s):

| # | Theorem | Formal Guarantee |
|---|---|---|
| 1 | `ternary_zero_mul_dot_equivalence` | `w.toInt * x = w.apply x` for all `w ∈ {-1, 0, +1}` (exact zero-multiplication equivalence). |
| 2 | `ternary_sign_symmetry_dot_negation` | `dot3 (-w) x = -(dot3 w x)` for all 27 ternary triples. |
| 3 | `lut_sign_symmetry_halving_exact` | Exact `(3^g - 1)/2 = 4, 13, 40` for `g = 2, 3, 4`; `g = 2, 3` fit `<= 16` SIMD entries, `g = 4` spills (`41 > 16`). |
| 4 | `lut_half_size_general_identity` | `2 * ((3^g - 1) / 2) + 1 = 3^g` universally for all `g : Nat`. |
| 5 | `tl1_two_way_lut_exactness` | Exhaustive proof over all 9 ternary pairs that 4-entry sign-factored TL1 equals `w0*x0 + w1*x1`. |
| 6 | `tl2_three_way_lut_exactness` | Exhaustive proof over all 27 ternary triples that 13-entry `three_lut_ctor` TL2 equals `w0*x0 + w1*x1 + w2*x2`. |
| 7 | `grouped_lut_inner_add_reduction` | Exact `g`-fold inner-loop addition reduction: `(M * G) * g = M * (g * G)`. |
| 8 | `lut_amortized_add_dominance` | Total LUT adds `M * G + G * B_g < M * (g * G)` strictly whenever `B_g < M * (g - 1)`. |
| 9 | `tl2_bit_packing_compression_vs_fp16` | TL2 5-bit/3-weight packing gives exact `9.6x` compression vs FP16 and strictly beats 2-bit (`5 < 6`). |
| 10 | `tl1_bit_packing_compression_vs_fp16` | TL1 4-bit/2-weight packing gives exact `8x` compression vs FP16 and `16x` vs FP32. |
| 11 | `zero_weight_sparsity_identity` | Zero ternary weights contribute exact `0` (`acc + 0.apply x = acc`). |

## Verified Benchmark Metrics (`sim.py`, `512 x 768` & `4096 x 12288`, seed `42`)

| Kernel | Muls | FP64 Max Err | LUT Entries (vs `3^g`) | 16B SIMD Fit | Adds (`512x768`) | Add Red (`4096x12288`) | Bits/W | **HBM vs FP16** |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `FP64 Ref` | `393,216` | `0.00e+00` | — | — | `393,216` (`1.00x`) | `1.000x` | `16.000` | `1.00x` |
| `Add-Only` | `0` | `4.97e-14` | — | — | `393,216` (`1.00x`) | `1.000x` | `2.000` | `8.00x` |
| **`TL1 (g=2)`** | **`0`** | **`4.97e-14`** | `4 + 0` (vs `9`) | **YES (`<=16`)** | `197,376` (`1.99x`) | `1.999x` | `2.000` | `8.00x` |
| **`TL2 (g=3)`** | **`0`** | **`4.26e-14`** | **`13 + 0`** (vs `27`) | **YES (`<=16`)** | **`133,632` (`2.94x`)** | **`2.993x`** | **`1.667`** | **`9.60x`** |
| `TL4 (g=4)` | `0` | `5.68e-14` | `40 + 0` (vs `81`) | NO (`>16` spill) | `105,216` (`3.74x`) | `3.965x` | `1.750` | `9.14x` |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
