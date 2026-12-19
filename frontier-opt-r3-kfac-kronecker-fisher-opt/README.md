# K-FAC & Shampoo Kronecker-Factored Second-Order Preconditioning (`frontier-opt-r3-kfac-kronecker-fisher-opt`)

Pure fundamental algorithmic optimization eliminating the $O(d^6)$ full-matrix Fisher inversion and $O(d^4)$ memory blowup down to $O(d^3)$ FLOPs and $O(d^2)$ memory with **exact machine-precision equivalence** (`< 1e-12`):

1. **K-FAC Kronecker Identity Elimination:** Replaces materialized $(A \otimes B)^{-1}\operatorname{vec}(G)$ with $\operatorname{vec}(B^{-1} G A^{-1})$ via two $d \times d$ Cholesky solves — collapsing FLOPs from $\frac{1}{3}d^6 + 3d^4$ to $\frac{14}{3}d^3$ (`1,198,537.1x` fewer FLOPs and `32,768x` less memory at $d = 256$).
2. **Shampoo Coupled Newton-Schulz Inverse Square Root:** Replaces dense $d^2 \times d^2$ eigendecomposition $(A \otimes B)^{-1/2}\operatorname{vec}(G)$ with GEMM-only Frobenius-scaled Coupled Newton-Schulz ($Y_{k+1} = Y_k T_k, Z_{k+1} = T_k Z_k, T_k = \frac{1}{2}(3I - Z_k Y_k)$) computing $B^{-1/2} G A^{-1/2}$ in `10–13` iterations (`943,718.4x` fewer FLOPs at $d = 256$, zero eigendecomposition).

---

## Verified Headline Metrics (`sim.py`, FP64, $\lambda = 0.05$)

| $d$ | K-FAC Max Err | Shampoo NS Max Err | NS Iters | K-FAC FLOP Collapse | Shampoo FLOP Collapse | Memory Collapse | Materialized Mem | Factored Mem | CPU Wall Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | `8.53e-14` | `1.14e-13` | 10 | `41.7x` | `37.2x` | `32x` | `0.03 MB` | `0.001 MB` | `4.3x` |
| 16 | `1.42e-13` | `7.21e-13` | 10 | `302.9x` | `297.3x` | `128x` | `0.50 MB` | `0.004 MB` | `44.0x` |
| 24 | `1.99e-13` | `1.24e-13` | 11 | `1,002.9x` | `914.8x` | `288x` | `2.53 MB` | `0.009 MB` | `117.7x` |
| 32 | `2.27e-13` | `1.72e-13` | 11 | `2,361.1x` | `2,168.5x` | `512x` | `8.00 MB` | `0.016 MB` | `103.9x` |
| 64 | OOM/skip | OOM/skip | 11 | `18,765.7x` | `17,347.8x` | `2,048x` | `128.00 MB` | `0.062 MB` | N/A |
| 100 | OOM/skip | OOM/skip | 12 | `71,492.9x` | `60,810.8x` | `5,000x` | `762.94 MB` | `0.153 MB` | N/A |
| 128 | OOM/skip | OOM/skip | 12 | `149,878.9x` | `127,529.5x` | `8,192x` | `2.00 GB` | `0.250 MB` | N/A |
| 256 | OOM/skip | OOM/skip | 13 | **`1,198,537.1x`** | **`943,718.4x`** | **`32,768x`** | **`32.00 GB`** | **`1.000 MB`** | N/A |

*(Pure asymptotic $d^6 / d^3 = d^3$ ratio is `1,000,000x` at $d=100$ and `16,777,216x` at $d=256$; table reports exact realized FLOP ratios including Cholesky/solve/GEMM prefactors.)*

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Pure Lean 4 `Init` only (**ZERO `Mathlib`**, **ZERO `sorry`**, **ZERO custom axioms**) — **16 public theorems**:

1. `kron_mixed_product_2x2` — Exact algebraic proof of $(A \otimes B)(C \otimes D) = (AC) \otimes (BD)$.
2. `kron_id_2x2` — Exact identity $I_2 \otimes I_2 = I_4$.
3. `kron_right_inverse_factoring` — $(A \otimes B)(A^{-1} \otimes B^{-1}) = I_4$.
4. `kron_left_inverse_factoring` — $(A^{-1} \otimes B^{-1})(A \otimes B) = I_4$.
5. `kron_vec_identity_2x2` — Exact column-major $(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(B X A^T)$.
6. `kfac_preconditioner_exact_general` — $(A \otimes B)\operatorname{vec}(B^{-1} G A^{-T}) = \operatorname{vec}(G)$.
7. `kfac_preconditioner_exact_symmetric` — For symmetric SPD factors, $(A \otimes B)\operatorname{vec}(B^{-1} G A^{-1}) = \operatorname{vec}(G)$.
8. `shampoo_kron_sqrt_factoring` — $(A_{\text{sq}} \otimes B_{\text{sq}})^2 = A \otimes B$, proving $(A \otimes B)^{-1/2} = A^{-1/2} \otimes B^{-1/2}$.
9. `newton_schulz_fixed_point` — Exact fixed-point preservation when $Z Y = 1$.
10. `newton_schulz_quadratic_residual_identity` — Exact polynomial identity $4 - x(3-x)^2 = (1-x)^2(4-x)$.
11. `newton_schulz_quadratic_contraction` — Exact quadratic contraction $r^2(3S + r) \le 4 S r^2$ for $0 \le r \le S$.
12. `complexity_collapse_2d3_lt_d6` — $2 d^3 < d^6$ for all $d \ge 2$.
13. `complexity_collapse_ratio_d3` — $d^6 / d^3 = d^3$ for all $d \ge 1$.
14. `concrete_d100_million_x_collapse` — $100^6 / 100^3 = 1{,}000{,}000$.
15. `memory_collapse_2d2_lt_d4` — $2 d^2 < d^4$ for all $d \ge 2$.
16. `shampoo_ns_cheaper_than_full_fisher` — $120 d^3 < d^6$ for all $d \ge 5$.

---

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
