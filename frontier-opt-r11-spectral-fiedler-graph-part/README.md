# Fiedler Laplacian Eigenvector Spectral Graph Bisection for Model/Graph Parallelism

Minimizes inter-GPU communication cut (`cut(S, V \ S)`) in distributed GNN and tensor-parallel computation graphs by computing the Fiedler eigenpair `(lambda_2, v_2)` of the Graph Laplacian `L = D - A` (and normalized `L_sym = D^{-1/2} L D^{-1/2}`) via **sparse Lanczos tridiagonalization with nullspace deflation (`O(m |E|)`)** and sweeping optimal **Cheeger conductance** thresholds, extended to **Recursive Spectral `k`-way Partitioning** (`k = 2, 4, 8` GPUs).

## Verified Benchmarks (`N = 256, 1024`; `k = 2, 4, 8` GPUs)

| Graph | `N` | `|E|` | `k` | `lambda_2(L)` | `phi(S)` | Cheeger OK | Contiguous Cut | Random Cut | **Spectral Cut** | **vs Contig** | **vs Random** |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| SBM-256 (4-blk) | 256 | 2,126 | 2 | `0.9898` | `0.0516` | True | `1,094` | `1,086` | **`293`** | **3.73×** | **3.71×** |
| SBM-256 (4-blk) | 256 | 2,126 | 4 | `0.9898` | `0.0516` | True | `1,620` | `1,589` | **`370`** | **4.38×** | **4.29×** |
| Mesh-256 (16×16) | 256 | 480 | 2 | `0.0384` | `0.0616` | True | `226` | `245` | **`30`** | **7.53×** | **8.17×** |
| Mesh-256 (16×16) | 256 | 480 | 4 | `0.0384` | `0.0616` | True | `342` | `369` | **`54`** | **6.33×** | **6.83×** |
| SBM-1024 (8-blk) | 1024 | 7,793 | 2 | `0.5841` | `0.0298` | True | `3,881` | `3,903` | **`536`** | **7.24×** | **7.28×** |
| SBM-1024 (8-blk) | 1024 | 7,793 | 4 | `0.5841` | `0.0298` | True | `5,821` | `5,816` | **`683`** | **8.52×** | **8.52×** |
| SBM-1024 (8-blk) | 1024 | 7,793 | 8 | `0.5841` | `0.0298` | True | `6,826` | `6,872` | **`759`** | **8.99×** | **9.05×** |
| Mesh-1024 (32×32) | 1024 | 1,984 | 2 | `0.0096` | `0.0222` | True | `967` | `979` | **`44`** | **21.98×** | **22.25×** |
| Mesh-1024 (32×32) | 1024 | 1,984 | 4 | `0.0096` | `0.0222` | True | `1,489` | `1,484` | **`84`** | **17.73×** | **17.67×** |
| Mesh-1024 (32×32) | 1024 | 1,984 | 8 | `0.0096` | `0.0222` | True | `1,713` | `1,706` | **`140`** | **12.24×** | **12.19×** |

- **Exact algebraic parity**: `max |x^T L x - 4 * cut| = 0.000e+00` (`< 1e-11`), `max |v_2^T 1| / sqrt(N) = 1.735e-17` (`< 1e-12`).
- **Cheeger inequality**: `lambda_2(L_sym) / 2 <= phi(S) <= sqrt(2 * lambda_2(L_sym))` verified on 10/10 benchmarks.

## Formal Lean 4 Proofs (`proofs.lean`)
Pure Lean 4 (`Init` only — `0` Mathlib imports, `0` `sorry`, `0` custom axioms, `0` warnings), **14 public theorems**:
1. `edge_laplacian_quad_identity`: single-edge quadratic form `a*w*(a-b) + b*w*(b-a) = w*(a-b)^2`
2. `graph_laplacian_quad_form_eq_sum`: `x^T L x = sum_{(u,v,w) in E} w * (x_u - x_v)^2`
3. `int_sq_nonneg`: `0 ≤ a * a`
4. `edge_energy_nonneg`: `0 ≤ w → 0 ≤ w * (a - b)^2`
5. `graph_laplacian_psd`: `w ≥ 0` implies `x^T L x ≥ 0` for all `x` (positive semidefiniteness)
6. `laplacian_const_nullspace`: `L * c = 0` for every constant vector `c`
7. `laplacian_ones_nullspace`: `L * 1 = 0` (`lambda_1 = 0`)
8. `quadForm_const_zero`: `c^T L c = 0`
9. `quadForm_shift_invariant`: `(x + c)^T L (x + c) = x^T L x`
10. `signInd_diff_sq`: `(signInd S u - signInd S v)^2 = if S u != S v then 4 else 0`
11. `quadForm_eq_four_times_cut`: for `x in {-1, +1}^n`, `x^T L x = 4 * cut(S, V \ S)`
12. `disconnected_component_zero_energy`: zero crossing edges implies `cut = 0` and `x^T L x = 0` (`lambda_2 = 0`)
13. `spectral_comm_volume_reduction`: `R`-fold cut reduction yields `R`-fold inter-GPU traffic reduction
14. `sparse_lanczos_beats_dense_eig`: `O(iters * |E|) < O(N^3)` work dominance for sparse graphs

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
PYTHONDONTWRITEBYTECODE=1 python3 sim.py
PYTHONDONTWRITEBYTECODE=1 python3 verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_fiedler_cache
```
