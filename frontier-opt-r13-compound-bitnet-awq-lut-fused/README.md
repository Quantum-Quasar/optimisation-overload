# Compounded BitNet 1.58-bit TL1 LUT + AWQ + RMSNorm Absorption Super-Kernel

End-to-end compounding of three orthogonal algebraic optimizations into a single transformer linear block (`batch=256, d_in=512, d_out=512` with `50x` activation outliers):

1. **RMSNorm-into-Weight Absorption:** $W' = \mathrm{diag}(\gamma) W$, eliminating the runtime RMSNorm $\gamma$ multiplication pass.
2. **AWQ Salient-Channel Equivalence Scaling:** $X' = (X / \mathrm{rms}) \cdot \mathrm{diag}(s)^{-1}$, $W'' = \mathrm{diag}(s) W' = \mathrm{diag}(s \odot \gamma) W$, folded offline to rescue 50x outlier channels from ternary dead-zone collapse with **0 extra HBM passes**.
3. **BitNet 1.58-bit TL1 Pairwise 9-Entry LUT GEMM:** Packs weight pairs $(w_{2p}, w_{2p+1}) \in \{-1, 0, 1\}^2$ bijectively into `Fin 9`, precomputes 9-entry activation LUTs with **0 multiplications**, and executes $K/2$ branchless LUT gathers + additions with **0 inner-loop weight multiplications** and **8x–10x weight compression**.

## Formal Verification (`proofs.lean`)

Pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`), **16 formally verified theorems** compiling with zero warnings:
- **Algebraic Fusion Soundness (Theorems 1–4):** Exact scalar and arbitrary-dimension dot-product invariance of `((X / rms) * gamma) @ W = ((X / rms) * s^{-1}) @ (diag(s * gamma) @ W)` before quantization.
- **TL1 Pairwise LUT Completeness (Theorems 5–8):** Strict bijection `{-1, 0, 1}^2 <-> Fin 9`, exact 0-multiplication 9-entry LUT completeness `tl1Lut x0 x1 (encodePair a b) = a*x0 + b*x1`, and arbitrary-length inner-product equivalence.
- **Multiplicative Compounding Gains (Theorems 9–16):** `0` inner weight multiplications vs `M * N * K`, `K / 2` paired step halving, exact `8x` (2-bit) and `10x` (5-trit/byte, `3^5 = 243 <= 256`) compression vs FP16, `0` extra RMSNorm/AWQ runtime passes, AWQ quadratic MSE reduction bound, tight ternary entropy bound (`3^41 < 2^65`), and exact `(256, 512, 512)` benchmark accounting.

## Ablation Table (`batch=256, d_in=512, d_out=512`, `50x` Outliers)

| Configuration | Pre-Quant / LUT Max Err | Outlier Zero-Rate | Outlier-Channel MSE | Total Output MSE | Inner Weight Mults | Weight Bytes (Compression) | Extra Norm/Scale Passes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline FP16 RMSNorm + Dense** | `0` (ref) | 0.0% | `0` (ref) | `0` (ref) | 67,108,864 | 524,288 B (1.0x) | 1 |
| **+ RMSNorm Absorption** | `2.498e-16` | 0.0% | `0` (exact) | `0` (exact) | 67,108,864 | 524,288 B (1.0x) | 0 |
| **+ RMSNorm + AWQ (Pre-Quant)** | `2.220e-16` | 0.0% | `0` (exact) | `0` (exact) | 67,108,864 | 524,288 B (1.0x) | 0 |
| **Unscaled Ternary (No AWQ)** | — | 100.0% | `0.005869` | `0.010731` | 0 (ternary) | 65,536 B (8.0x) | 0 |
| **Compounded RMSNorm+AWQ+TL1 LUT** | `8.882e-16` | **46.1%** | **`0.001087` (5.40x ↓)** | **`0.005898` (1.82x ↓)** | **0 (100% ↓)** | **65,536 B (8.0x) / 52,429 B (10.0x)** | **0** |

## Usage & Verification

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
