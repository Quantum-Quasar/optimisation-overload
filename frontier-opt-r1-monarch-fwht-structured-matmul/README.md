# `frontier-opt-r1-monarch-fwht-structured-matmul`: Fast Walsh-Hadamard Transform (FWHT) + Monarch / Butterfly Structured Matmul

Pure fundamental algorithmic optimization eliminating $O(N^2)$ dense Hadamard and structured linear-layer redundancy down to **$O(N \log_2 N)$ zero-multiplication butterfly transforms** and **$O(2 N^{3/2})$ batched-GEMM Monarch factorizations** ($M = P B_2 P^\top B_1$).

## Core Algorithms (`sim.py`)
1. **Iterative In-Place Butterfly FWHT (`fwht_inplace`):** Replaces explicit $H_N x$ (`N^2` MACs) with $\log_2 N$ butterfly stages executing exactly $N \log_2 N$ additions/subtractions and **zero multiplications** (`int64` bit-exact, `float64` `< 6e-15`).
2. **Exact Closed-Form Monarch Projection (`monarch_project` + `MonarchMatrix`):** Solves $\arg\min_{B_1, B_2} \|W - P B_2 P^\top B_1\|_F$ analytically via $m^2$ decoupled rank-1 SVDs of $m \times m$ subblocks ($N = m^2$), executing matvecs in $2 N^{3/2}$ MACs via contiguous batched BLAS GEMM (`np.matmul`).

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`, Pure `Init` Only)
11 theorems (10 core + 1 auxiliary lemma `lt_two_pow`) verified with `/home/spark/.elan/bin/lean proofs.lean` (0 `Mathlib`, 0 `sorry`, 0 custom `axiom`):
1. `hadamard2_orthogonality` — Exact Sylvester $H_2 H_2^\top = 2 I_2$ over `Int`.
2. `fwht2_eq_dense_hadamard2` — Butterfly FWHT equals dense $H_2 x$ for all vectors.
3. `hadamard4_orthogonality` — Exact Sylvester $H_4 H_4^\top = 4 I_4$ over `Int`.
4. `fwht4_eq_dense_hadamard4` — 2-stage butterfly FWHT equals dense $H_4 x$ for all vectors.
5. `hadamard8_orthogonality` — Exact Sylvester $H_8 H_8^\top = 8 I_8$ over `Int`.
6. `fwht8_eq_dense_hadamard8` — 3-stage iterative butterfly FWHT equals dense $H_8 x$ for all vectors.
7. `lt_two_pow` — Auxiliary induction lemma $k < 2^k$ for all $k \in \mathbb{N}$.
8. `fwht_flop_strict_dominance` — Exact $N \log_2 N < N^2$ for all $N = 2^k$.
9. `monarch_flop_strict_dominance` — Exact $2 N^{3/2} < N^2$ (`2 m^3 < m^4`) for all $m \ge 3$ ($N \ge 9$).
10. `monarch_compression_ratio_bound` — Exact $r$-fold FLOP & parameter reduction whenever $m \ge 2 r$.
11. `monarch_perm_involution` — Block-transpose permutation $P$ satisfies $P^2 = I$.

## Verified Empirical Metrics (`sim.py`, `batch_size = 32`)

### 1. FWHT vs Dense Sylvester Hadamard (`N = 64..4096`)
| $N$ | `int64` Max Err | `float64` Max Err | Dense MACs | FWHT Adds (0 mults) | Op Reduction | Dense (ms) | FWHT (ms) | Wall Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 64 | `0` | `1.33e-15` | 4,096 | 384 | 10.7× | 0.010 | 0.046 | 0.21× |
| 256 | `0` | `5.77e-15` | 65,536 | 2,048 | 32.0× | 0.098 | 0.148 | 0.66× |
| 1024 | `0` | `3.77e-15` | 1,048,576 | 10,240 | 102.4× | 1.002 | 0.558 | **1.80×** |
| 2048 | `0` | `3.77e-15` | 4,194,304 | 22,528 | 186.2× | 3.849 | 1.284 | **3.00×** |
| **4096** | **`0`** | **`3.89e-15`** | **16,777,216** | **49,152** | **341.3×** | **16.618** | **4.051** | **4.10×** |

### 2. Exact Monarch Factorization $M = P B_2 P^\top B_1$ (`N = 64..4096`)
| $N$ ($m$) | Exact Recovery Err | 5% Perturbed Err | Random i.i.d. Err | Dense MACs | Monarch MACs | FLOP Red. | Dense (ms) | Monarch (ms) | Wall Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 64 (8) | `3.99e-16` | `0.0438` | `0.7892` | 4,096 | 1,024 | 4.0× | 0.007 | 0.013 | 0.57× |
| 256 (16) | `3.58e-16` | `0.0468` | `0.8871` | 65,536 | 8,192 | 8.0× | 0.088 | 0.027 | **3.26×** |
| 1024 (32) | `3.96e-16` | `0.0484` | `0.9413` | 1,048,576 | 65,536 | 16.0× | 1.037 | 0.180 | **5.75×** |
| **4096 (64)** | **`4.81e-16`** | **`0.0492`** | **`0.9700`** | **16,777,216** | **524,288** | **32.0×** | **48.796** | **2.633** | **18.53×** |

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 -m pytest -q
python3 verify.py
```
