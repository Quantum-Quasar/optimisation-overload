# Pure Integer-Only (INT8/INT32) Softmax, GELU & RMSNorm for Edge NPUs

Wave 51 research lab demonstrating pure integer-only (INT8/INT32, zero FP32 instructions) Transformer nonlinearities using base-2 range-reduced 256-entry LUT Softmax, I-BERT 2nd-order integer polynomial GELU, and exact integer Newton-Raphson `isqrt` RMSNorm.

## Pathways Tested
1. **Novel Algorithm 1 — `IntOnly-RangeReduced-LUT256-Softmax` (`[PROMISING]`):** Shift-max + Q8 base-2 range reduction + 512-byte (256-entry uint16) $2^{-r}$ LUT + barrel shift + INT32 normalization.
2. **Novel Algorithm 2 — `IntOnly-I-BERT-PolyGELU-ISQRT-RMSNorm` (`[PROMISING]`):** Pure INT32 2nd-order polynomial `i-erf` GELU and bit-exact integer Newton-Raphson `isqrt` RMSNorm.
3. **Dead End D1 — `Direct-Unreduced-LUT256-Softmax` (`[NOT PROMISING]`):** Indexing a 256-entry LUT directly over $[0, 64)$ (step `0.25`) without base-2 range reduction.
4. **Dead End D2 — `FixedPoint-Taylor3-Unclamped-Exp` (`[NOT PROMISING]`):** Evaluating $1 + x + x^2/2 + x^3/6$ directly in fixed-point without range reduction.

## Headline Quantitative Results (Deterministic `seed=2026`)
| Operator / Pathway | Max Abs Error vs FP64 | FP32 Units | SRAM / Area ($\mu\text{m}^2$) | Energy (pJ/vec64) |
| :--- | :---: | :---: | :---: | :---: |
| **`IntOnly-RangeReduced-LUT256-Softmax` (C1)** | **`0.000293`** (`128.1x` < D1) | **`0`** | `512 B` / **`1450`** | **`4.8`** (`4.25x` < FP32) |
| **`IntOnly-I-BERT-PolyGELU` (C2)** | **`0.01817`** (on $[-4,4]$) | **`0`** | Shared INT32 ALU | Shared |
| **`IntOnly-ISQRT-RMSNorm` (C2)** | **`0.000032`** (`3.17e-5`) | **`0`** | Shared INT32 ALU | Shared |
| `Hybrid-INT8-FP32-VecUnit` (Baseline) | `~1e-7` | `16` | `6800` (`4.69x` larger) | `20.4` |
| `Direct-Unreduced-LUT256` (D1) | `0.03751` (`128.1x` worse) | `0` | `512 B` | `4.5` |
| `FixedPoint-Taylor3-Unclamped` (D2) | **`-5.67` at $x=-4$ (neg prob!)** | `0` | — | Broken |

## Reproduction
```bash
/usr/bin/lean integer-only-i-bert-softmax-lut/proofs.lean
python3 integer-only-i-bert-softmax-lut/verify.py
pytest -q integer-only-i-bert-softmax-lut/
```
