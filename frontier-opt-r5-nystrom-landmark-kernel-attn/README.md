# Pivoted-Cholesky Nyström Kernel Attention (`frontier-opt-r5-nystrom-landmark-kernel-attn`)

Pure algorithmic kernel/attention optimization collapsing $O(N^2 d)$ attention into $O(N m d + m^3)$ ($m \ll N$) without ever materializing the $N \times N$ attention matrix:

1. **Matrix-Free Pivoted-Cholesky Landmark Selection:** Greedily selects $p_t = \arg\max_i d_i$ using only $O(N d)$ single-column evaluations, strictly reducing the Schur-complement trace at every step and capturing rare needle/outlier tokens that uniform landmarks miss.
2. **GEMM-Only Iterative Moore-Penrose Pseudoinverse:** Computes $W^+$ via Frobenius-scaled Newton-Schulz ($Z_0 = W^\top / \|W\|_F^2$, $Z_{k+1} = Z_k(2I - W Z_k)$) with zero SVD/eigendecomposition, hitting `< 1e-14` accuracy in ~20 $m \times m$ GEMMs.
3. **Exact Rank-$m$ Recovery:** When $\operatorname{rank}(K) \le m$, achieves **`1.02e-15`** relative Frobenius error ($N=256, r=m=16$).

---

## Verified Headline Metrics (`sim.py`, FP64)

### 1. Accuracy vs Landmark Count $m$ ($N = 1024, d = 64$, 8 semantic clusters + 12 needle outliers)

| $m$ | Uniform $K$ Err | Pivoted $K$ Err | Uniform Output Err | Pivoted Output Err | Output Error Reduction |
|---:|---:|---:|---:|---:|---:|
| 8 | `6.038e-01` | `9.426e-01` | `8.369e-01` | `1.004e+00` | `0.8x` |
| 16 | `1.060e-01` | `7.394e-01` | `6.711e-01` | `6.001e-01` | `1.1x` |
| 24 | `7.555e-02` | `1.190e-01` | `6.711e-01` | `2.311e-02` | **`29.0x`** |
| 32 | `7.849e-02` | `6.169e-02` | `6.709e-01` | `1.872e-02` | **`35.8x`** |
| 64 | `3.397e-02` | `2.932e-02` | `6.706e-01` | **`1.580e-02`** | **`42.5x`** |

### 2. Complexity & Memory Collapse ($m = 64, d = 64$, $N = 512 \dots 8192$)

| $N$ | $N/m$ | Realized FLOP Collapse | Memory Collapse | Exact Mem (FP64) | Nyström Mem (FP64) | Exact CPU | Nyström CPU | Wall Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | `8x` | `2.2x` | `7.1x` | `2.00 MB` | `0.28 MB` | `3.3 ms` | `2.8 ms` | `1.2x` |
| 1024 | `16x` | `7.0x` | `15.1x` | `8.00 MB` | `0.53 MB` | `18.1 ms` | `4.5 ms` | `4.0x` |
| 2048 | `32x` | `19.5x` | `31.0x` | `32.00 MB` | `1.03 MB` | `222.0 ms` | `8.6 ms` | `25.7x` |
| 4096 | `64x` | `48.5x` | `63.0x` | `128.00 MB` | `2.03 MB` | `1402.4 ms` | `32.2 ms` | **`43.6x`** |
| 8192 | **`128x`** | **`110.3x`** | **`127.0x`** | **`512.00 MB`** | **`4.03 MB`** | skipped | `79.6 ms` | N/A |

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Pure Lean 4 `Init` only (**ZERO `Mathlib`**, **ZERO `sorry`**, **ZERO custom axioms**) — **14 public theorems**:

1. `schur_complement_zero_iff_exact_nystrom` — Block Nyström exactness iff Schur complement $D - B^\top W^+ B = 0$.
2. `rank1_psd_exact_nystrom_reconstruction` — Exact zero-error reconstruction for any rank-1 PSD matrix.
3. `rank2_psd_exact_nystrom_reconstruction` — Exact adjugate-inverse identity proving zero-error reconstruction for any rank-2 PSD Gram matrix.
4. `schur_diagonal_nonincreasing` — $d_p d_i - v_i^2 \le d_p d_i$ for all entries $i$.
5. `schur_pivot_diagonal_annihilated` — Chosen pivot residual drops to exact zero ($d_p^2 - d_p^2 = 0$).
6. `schur_trace_strictly_decreases` — Any positive pivot $d_p > 0$ strictly decreases residual trace.
7. `greedy_max_pivot_optimal_bound` — Greedy $\arg\max_i d_i$ maximizes guaranteed single-step trace drop.
8. `ns_pinv_fixed_point` — Newton-Schulz pseudoinverse preserves exact fixed point $W Z = 1$.
9. `ns_pinv_quadratic_residual` — Exact quadratic convergence identity $1 - w(z(2 - w z)) = (1 - w z)^2$.
10. `ns_pinv_residual_nonneg` — Post-step residual is always non-negative.
11. `nystrom_flop_dominance_linear` — $N m d < N^2 d$ for all $m < N, d > 0$.
12. `nystrom_full_cost_beats_exact` — $2 N m d + m^3 < N^2 d$ for $4m \le N$ and $m^2 < 2 N d$.
13. `nystrom_memory_collapse` — $N m + m^2 < N^2$ for $2m \le N, m > 0$.
14. `concrete_8192_128x_collapse` — Exact `128x` collapse at $N = 8192, m = 64$.

---

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
