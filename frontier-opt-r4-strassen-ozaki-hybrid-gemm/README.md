# Compound Strassen-Winograd / AlphaEvolve-48 + Ozaki-I Triangular INT8 Hybrid GEMM (`frontier-opt-r4-strassen-ozaki-hybrid-gemm`)

Compounds **Strassen-Winograd-CSE** (`7` mults, `15` adds) and **AlphaEvolve 48-mult (`4×4`)** outer recursion with **Ozaki-I triangular-pruned INT8-emulated FP64** base-case GEMMs, backed by 11 machine-checked pure Lean 4 theorems and exact `<1e-13` FP64 parity in NumPy.

## Technical Overview

Two orthogonal algorithmic speedups compound multiplicatively for FP64 GEMM on INT8-heavy GPUs (`INT8/FP64 = 64x–128x`):
1. **Outer Bilinear Recursion:** Strassen-Winograd-CSE (`k` levels) cuts base block multiplications from $8^k$ to $7^k$ (`49` vs `64` at $k=2$; AlphaEvolve $4\times 4$ cuts further to `48`).
2. **Inner Ozaki-I Triangular INT8 Emulation:** Error-free power-of-2 mantissa slicing splits each FP64 base block into $S=10$ signed `int8` slices (`b=6` bits/slice, values in `[-64, 64]`) and prunes sub-epsilon cross-terms $p + q \ge S$, cutting slice-GEMMs from $S^2 = 100$ to $T(S) = S(S+1)/2 = 55$.
3. **Compounded Work Reduction:** Total INT8 base-block GEMMs drop from $8^2 \cdot 10^2 = 6,400$ to **$7^2 \cdot 55 = 2,695$ (`-57.89%` vs Classical-Square; `-23.44%` vs Standalone Ozaki-Tri)**—and **`2,640` (`-58.75%`)** with AlphaEvolve-48—while preserving exact **`<1e-13` FP64 parity**.

## Lean 4 Theorem Inventory (`proofs.lean`)

Verified with pure Lean 4 `Init` only (0 external libraries, 0 `sorry`, 0 custom axioms):

1. `strassen_winograd_2x2_exact` — Exact 2×2 Strassen-Winograd-CSE algebraic identity (7 mults, 15 adds) over `Int`.
2. `ozaki_mantissa_slicing_bilinear_exact` — Exact bilinear mantissa-slicing expansion $(\sum a_p)(\sum b_q) = \sum_p \sum_q a_p b_q$.
3. `strassen_ozaki_bilinear_composition_exact` — Exact bilinear composition of Strassen-Winograd outer recursion with mantissa-sliced base GEMMs.
4. `triangular_slice_count_formula` — Closed-form Ozaki-I triangular slice count: $2 \cdot \text{triCount}(S) = S(S+1)$.
5. `ozaki_triangular_pruning_strict_savings` — Strict pruning savings $\text{triCount}(S) < S^2$ for $S \ge 2$.
6. `strassen_pow_strictly_lt_classical` — Strict asymptotic block reduction $7^k < 8^k$ for $k \ge 1$.
7. `alphaevolve_48_beats_strassen_49` — $48 \cdot T(S) < 49 \cdot T(S) < 64 \cdot T(S)$ for $S \ge 1$.
8. `compound_work_reduction_bound` — Exact compound reduction $7^k T(S) < 8^k S^2$ and $2 \cdot 7^k T(S) = 7^k S(S+1)$.
9. `compound_strictly_beats_standalone_ozaki_and_strassen` — Hybrid strictly beats both $8^k T(S)$ and $7^k S^2$.
10. `hybrid_crossover_vs_standalone_ozaki` — Size crossover: $7 W_{\text{base}} + W_{\text{add}} < 8 W_{\text{base}} \iff W_{\text{add}} < W_{\text{base}}$.
11. `hybrid_crossover_vs_native_fp64` — GPU throughput crossover on INT8-heavy GPUs with ratio $R$: $T(S) < R \implies 7^k T(S) < 7^k R < 8^k R$.

## Verified Benchmark Metrics (`sim.py`)

### Exact FP64 Parity (`N=64, Strassen k=2, Ozaki-I S=10, b=6`)
- **Hybrid Max Abs Error:** `9.237e-14` (`< 1e-13`)
- **Hybrid Relative Frobenius Error:** `1.505e-15`
- **INT8 Slice-GEMMs (`k=2`):** `2,695` (`Strassen-k2 + Ozaki-Tri`) / `2,640` (`AlphaEvolve-48 + Ozaki-Tri`) vs `3,520` (`Standalone Ozaki-Tri`) vs `6,400` (`Classical + Square Ozaki`).

### Effective FP64 TFLOPS at `N = 16,384` (Above Crossover $N^*$)

| GPU Profile | Method | Base Slice-GEMMs | Eff. FP64 TFLOPS | Speedup vs FP64 | Time (ms) |
|---|---|---:|---:|---:|---:|
| **L40S-INT8-Heavy** | Native FP64 Classical | — | 9.69 | 1.00x | 907.75 |
| *(11.4T FP64 / 1466T INT8)* | Strassen-k2 (Native FP64) | — | 11.03 | 1.14x | 797.32 |
| *(Crossover $N^* = 12,288$)* | Ozaki-I Full-Square (S=10) | 6,400 | 11.27 | 1.16x | 780.42 |
| | Ozaki-I Triangular (S=10) | 3,520 | 20.26 | 2.09x | 434.27 |
| | **Strassen-k2 + Ozaki-Tri [Ours]** | **2,695** | **21.49** | **2.22x** | **409.38** |
| | **AlphaEvolve-48 + Ozaki-Tri [Ours+]** | **2,640** | **21.36** | **2.20x** | **411.82** |
| **Blackwell-Infer-INT8** | Native FP64 Classical | — | 44.54 | 1.00x | 197.49 |
| *(52.4T FP64 / 3352T INT8)* | Ozaki-I Full-Square (S=10) | 6,400 | 25.73 | 0.58x | 341.80 |
| *(Crossover $N^* = 13,568$)* | Ozaki-I Triangular (S=10) | 3,520 | 46.20 | 1.04x | 190.40 |
| | **Strassen-k2 + Ozaki-Tri [Ours]** | **2,695** | **48.15** | **1.08x** | **182.69** |

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
