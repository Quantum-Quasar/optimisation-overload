# Sub-2-Bit (1.58-Bit Ternary) LUT-Packed Tensor Core & SIMD-Add-Only Kernels (`ternary-bitnet-158-lut-kernels`)

Wave 29 research lab implementing exact 5-trit-per-byte base-3 packing (`1.60 bits/trit`, 99.06% of $\log_2 3$), sign-symmetric zero-multiplication SIMD-add-only LUT GEMV/GEMM kernels, on-the-fly Register-LUT 5-trit-to-FP4-E2M1 Tensor Core unpacking, and exact analytical roofline comparisons against FP4-E2M1 and MXFP4-16.

## Problem Statement

BitNet b1.58 ternary weights $w \in \{-1, 0, +1\}$ have entropy $\log_2 3 \approx 1.58496\text{ bits/trit}$. Naive 2-bit (`INT2`) packing wastes 25% extra HBM bytes, runtime `/3, %3` base-3 unpacking starves the ALU below HBM3e bandwidth, and pure SIMD-add-only LUT kernels suffer a $15\times$ compute-bound regime inversion against FP4 Tensor Cores during large-batch prefill ($B \gg B_{\text{cross}}$).

## Pathways Tested

- **Novel Algorithm 1 (`Base3-5Trit-SymLUT-GEMV`):** Exact 5-trit-per-byte bijection (`0..242` in `uint8`) + sign-symmetry folding $f(-t) = 242 - f(t)$ (halving LUT construction to 121 active entries, with byte `121` identically zero) + direct byte-indexed SIMD-add-only inner loop (`0` multiplications, `0` divmod ops).
- **Novel Algorithm 2 (`Roofline-Adaptive-Ternary-FP4-Dispatch`):** Dispatches `Base3-5Trit-SymLUT` in memory-bound decode ($B < B_{\text{cross}}$) and an exact 243-entry Register-LUT (`{0x0, 0x2, 0xA}` for `{0, +1, -1}`, `0.0` dequant error) feeding FP4 Tensor Cores in compute-bound prefill ($B \ge B_{\text{cross}}$) while keeping `1.60 b/param` HBM storage everywhere.
- **Strong Baselines:** Exact INT64/FP64 GEMM, `FP4-E2M1` Tensor Core (`4.00 b/w`), `MXFP4-16` Tensor Core (`4.50 b/w`).
- **Falsified Dead Ends:**
  - **D1 (`Runtime-DivMod3-Unpack`):** 20 inner-loop ops/byte ($10\times$ vs SymLUT), ALU-capped at 180 TFLOPS on B200 by $B=4$.
  - **D2 (`Pure-SIMD-LUT-Prefill-GEMM`):** Compute-capped at 600 TFLOPS past $B_{\text{cross}} = 18.75$ ($15\times$ slower than FP4 TC at $B \ge 512$).
  - **D3 (`Naive-2Bit-INT2-Packing`):** `2.00 b/w` wastes 25% HBM bandwidth vs `1.60 b/w` during decode (`63.9` vs `79.8` TFLOPS at $B=1$).

## Headline Verified Results (B200, $8192 \times 8192$)

| Pathway | Bits / Weight | $B=1$ Decode (TFLOPS) | $B=4$ (TFLOPS) | $B=64$ Mid-Batch (TFLOPS) | $B=512$ Prefill (TFLOPS) | Exact Parity | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Base3-5Trit-SymLUT-GEMV`** | **1.60** (99.1% Shannon) | **79.8** (**2.49x** vs FP4) | **316.9** | 600.0 | 600.0 | 0 INT64 err / 5.68e-14 FP64 | **`PROMISING`** (Decode) |
| **`Roofline-Adaptive-Hybrid`** | **1.60** | **79.8** (**2.81x** vs MXFP4) | **316.9** | **4428.1** (**2.30x** vs FP4) | **8640.0** (**14.4x** vs LUT) | **0.0** FP4-TC err | **`PROMISING`** (All $B$) |
| `FP4-E2M1 TC` (Baseline) | 4.00 | 32.0 | 127.5 | 1927.5 | 9000.0 | Exact on `{-1,0,+1}` | Baseline |
| `MXFP4-16 TC` (Baseline) | 4.50 | 28.4 | 113.4 | 1724.6 | 9000.0 | Exact on `{-1,0,+1}` | Baseline |
| `Runtime-DivMod3-Unpack` (D1) | 1.60 | 79.8 | 180.0 (**1.76x slower**) | 180.0 (**24.6x slower**) | 180.0 | 0 INT64 err | **`NOT PROMISING`** |
| `Pure-SIMD-LUT-Prefill` (D2) | 1.60 | 79.8 | 316.9 | 600.0 (**7.38x slower**) | 600.0 (**15.0x slower**) | 0 INT64 err | **`NOT PROMISING`** |
| `Naive-2Bit-INT2-Packing` (D3) | 2.00 | 63.9 (**1.25x slower**) | 254.0 | 600.0 | 600.0 | 0 INT64 err | **`NOT PROMISING`** |

## Reproduction

```bash
/usr/bin/lean ternary-bitnet-158-lut-kernels/proofs.lean
python3 ternary-bitnet-158-lut-kernels/verify.py
pytest -q ternary-bitnet-158-lut-kernels/
```
