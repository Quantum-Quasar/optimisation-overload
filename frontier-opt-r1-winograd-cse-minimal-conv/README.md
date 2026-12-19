# Winograd Minimal Filtering `F(2×2, 3×3)` & `F(4×4, 3×3)` with Algebraic CSE

Fundamental algorithmic optimization of 2D $3 \times 3$ convolution via Cook-Toom / Chinese Remainder Theorem (CRT) polynomial minimal filtering, algebraic Common Subexpression Elimination (CSE) on the transform networks $B^T$, $G$, $A^T$, Vandermonde conditioning analysis across FP64/FP32/FP16, and machine-checked Lean 4 proofs.

## Overview
- **Minimal Multiplications:** Winograd's theorem reduces $m \times m$ output-tile $3 \times 3$ convolution from $9 m^2$ to $(m + 2)^2$ multiplications:
  - **`F(2×2, 3×3)`**: `16` vs `36` mults per tile (**`2.25×` reduction**).
  - **`F(4×4, 3×3)`**: `36` vs `144` mults per tile (**`4.00×` reduction**).
- **Algebraic CSE Transform Networks:** Exploiting even/odd row symmetry and shared subexpressions (`t0 = x4 - 4*x2`, `t1 = x3 - 4*x1`, `t2 = x4 - x2`, `s = x3 - x1`) reduces 1D `F(4,3)` $B^T x$ from `30` dense (`16` sparse) additions down to **`12` additions and `0` general multiplications** (power-of-2 shifts only): **`144` adds vs `192` sparse (`-25.0%`) vs `360` dense (`-60.0%`)** for 2D $B^T d B$. Likewise, 2D $A^T M A$ drops to **`100` CSE adds vs `140` sparse (`-28.6%`) vs `200` dense (`-50.0%`)**.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
Verified with pure Lean 4 core (`Init` only — **0 `Mathlib`, 0 `sorry`, 0 custom axioms**, **10 theorems**):
1. `winograd_f23_1d_y0_exact` — Exact algebraic equivalence of 1D Cook-Toom `F(2,3)` output `y0` over `Int`.
2. `winograd_f23_1d_y1_exact` — Exact algebraic equivalence of 1D Cook-Toom `F(2,3)` output `y1` over `Int`.
3. `winograd_f43_bt_cse_exact` — Exact 6-lane equivalence of 12-add CSE $B^T x$ vs direct $B^T x$ over `Int`.
4. `winograd_f43_at_cse_exact` — Exact 4-lane equivalence of 10-add CSE $A^T m$ vs direct $A^T m$ over `Int`.
5. `winograd_1d_f23_mult_reduction` — 1D `F(2,3)`: `4 < 6` (`1.5×` reduction).
6. `winograd_2d_f22_33_mult_reduction` — 2D `F(2×2, 3×3)`: `16 < 36` (`2.25×` reduction).
7. `winograd_2d_f44_33_mult_reduction` — 2D `F(4×4, 3×3)`: `36 < 144` (`4.00×` reduction).
8. `winograd_general_1d_dominance` — $\forall m, r \ge 2,\; m + r - 1 < m r$.
9. `winograd_general_2d_dominance` — $\forall m, r \ge 2,\; (m + r - 1)^2 < (m r)^2$.
10. `cse_2d_transform_addition_savings` — 2D $B^T d B$ (`144` vs `192` sparse / `360` dense) and $A^T M A$ (`100` vs `140` / `200`) savings.

## Verified Metrics (`seed=2026`)

### 1. Exact Numerical Parity (FP64 vs `scipy.signal.correlate2d`)
| Check | Max Abs Error (FP64) |
| :--- | ---: |
| `F(2×2, 3×3)` CSE vs SciPy (`34×34 -> 32×32`) | `3.553e-15` |
| `F(4×4, 3×3)` CSE vs SciPy (`34×34 -> 32×32`) | `4.041e-14` |
| `F(4×4, 3×3)` $B^T$ CSE vs Dense `B^T d B` | `4.263e-14` |
| `F(4×4, 3×3)` $A^T$ CSE vs Dense `A^T M A` | `8.527e-14` |

### 2. Vandermonde Conditioning & Precision Error Growth (`N=2, C=16->16, 24×24 out`)
| Variant | $\kappa_2(B^T)$ | $\kappa_2(G)$ | $\kappa_2(A^T)$ | FP64 Rel $L_2$ | FP32 Rel $L_2$ | FP16 Rel $L_2$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `F(2×2, 3×3)` | 2.41 | 2.00 | 1.00 | `5.10e-16` | `1.66e-07` | `8.29e-04` |
| `F(4×4, 3×3)` | 20.07 | 4.01 | 11.27 | `1.97e-15` | `1.04e-06` | `3.88e-03` |
| `F(6×6, 3×3)` [frac $\pm\frac{1}{2}$] | 30.95 | 2.51 | 141.81 | `4.12e-15` | `2.10e-06` | `7.54e-03` |
| `F(6×6, 3×3)` [int $\pm 3$] | 429.51 | 26.23 | 405.64 | `1.92e-13` | `1.00e-04` | **`7.39e-01`** |

### 3. FLOP Accounting & Real BLAS Speedup (`N=4, C=512->512, 16×16 out, FP32`)
- **Multiplications:** Direct `2,415.92M` (`1.00×`) $\to$ `F(2×2)` `1,073.74M` (**`2.25×`**) $\to$ `F(4×4)` `603.98M` (**`4.00×`**).
- **2D $B^T d B$ Additions (`F(4×4)`):** CSE `4.72M` vs Sparse `6.29M` (**`-25.0%`**) vs Dense `11.80M` (**`-60.0%`**).
- **Isolated BLAS GEMM Wall-Clock:** Direct `34.62 ms` vs `F(4×4)` `17.36 ms` (**`1.99×` real CPU BLAS speedup**).
- **End-to-End CSE vs Dense Transform (`F(4×4)`):** `54.22 ms` vs `84.08 ms` (**`1.55×` faster** from CSE alone).

## Reproduction
```bash
PYTHONDONTWRITEBYTECODE=1 python3 sim.py
PYTHONDONTWRITEBYTECODE=1 python3 verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache_winograd
/home/spark/.elan/bin/lean proofs.lean
```
