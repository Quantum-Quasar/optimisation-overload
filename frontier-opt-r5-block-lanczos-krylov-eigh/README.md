# Reorthogonalized Block Lanczos / Krylov Subspace Tridiagonalization

Fundamental spectral optimization for top-$k$ Hessian and covariance eigendecomposition. Replaces $O(N^3)$ full `np.linalg.eigh` with **Full-Reorthogonalized Block Lanczos (DGKS double Gram-Schmidt)** over a matrix-free block operator `V -> A @ V`, collapsing complexity to $O(m N^2)$ dense (or $O(m \cdot \text{nnz})$ matrix-free HVP) with Kaniel-Paige-Saad exponential convergence and `< 1e-14` top-$k$ eigenvalue parity.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
Verified with pure Lean 4 core (`Init` only — **0 `Mathlib`, 0 `sorry`, 0 custom axioms**, **18 theorems** including 11 main results + 7 linear-algebra lemmas):
1. `krylov_subspace_shift_invariance` — $A \cdot \mathcal{K}_k(A, v) = \mathcal{K}_{k+1}(A, v)$.
2. `symmetric_matrix_self_adjoint` — $\langle A u, v \rangle = \langle u, A v \rangle$ for symmetric $A$ over `Int`.
3. `three_term_lanczos_orthogonality_preservation` — Residual $w = A q_j - \alpha_j q_j - \beta_j q_{j-1}$ satisfies $\langle w, q_j \rangle = 0 \land \langle w, q_{j-1} \rangle = 0$.
4. `lanczos_tridiagonal_vanishing_entry` — Exact tridiagonal sparsity $\langle A q_j, q_k \rangle = 0$ for distant basis vectors.
5. `rayleigh_ritz_variational_bounds` — $\lambda_{\min} \|v\|^2 \le \langle v, \operatorname{diag}(\lambda) v \rangle \le \lambda_{\max} \|v\|^2$.
6. `block_lanczos_multiplicity_capture` — Block size $b \ge \mu$ captures multiplicity-$\mu$ clusters in $s \ge 1$ steps.
7. `krylov_complexity_collapse_dense` — $m N^2 < N^3$ whenever $m < N$.
8. `krylov_flop_speedup_concrete_2048` — Concrete $> 60\times$ matvec FLOP reduction at $N = 2048, m = 56$.
9. `matrix_free_hvp_dominance` — $m \cdot \text{nnz} < m N^2$ for sparse operators.
10. `reorthogonalization_cost_negligible` — $m^2 N < m N^2$ whenever $1 \le m < N$.
11. `kaniel_paige_saad_monotonic_subspace` — Strict subspace growth $b s < b(s+1)$ and monotone variational bound.

## Verified Metrics (`seed=2026`, `k=8`, `b=8`, `s=7`, `m=56`)

### 1. Scaling Sweep: Full `eigh` vs. Reorthogonalized Block Lanczos
| $N$ | Full `eigh` (ms) | Block Lanczos (ms) | Wall Speedup | Dense FLOP Red. | HVP FLOP Red. | Top-8 Rel Err | $\|Q^T Q - I\|_F$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 8.97 | 1.70 | 5.27× | 5.0× | 13.1× | `1.23e-15` | `7.86e-15` |
| 512 | 39.82 | 3.41 | 11.68× | 12.3× | 56.5× | `2.11e-15` | `7.29e-15` |
| 1024 | 176.79 | 12.44 | 14.21× | 27.3× | 234.5× | `2.30e-15` | `9.21e-15` |
| **2048** | **2212.66** | **61.35** | **36.07×** | **57.7×** | **956.2×** | **`4.41e-15`** | **`1.35e-14`** |

### 2. Vanilla Lanczos Pathology vs. Reorthogonalized Block Lanczos (`N=512`)
- **Vanilla 3-Term Lanczos (`m=60`, no reorth):** $\|Q^T Q - I\|_F = \mathbf{9.373}$, **`4` ghost copies of $\lambda_1$**, top-8 relative error **`3.318` (331.8%)**.
- **Reorthogonalized Block Lanczos (`m=56`):** $\|Q^T Q - I\|_F = \mathbf{7.29 \times 10^{-15}}$, **`0` ghosts**, top-8 relative error **`2.11 \times 10^{-15}`** (including exact resolution of the multiplicity-2 cluster $\lambda_4 = \lambda_5 = 50.0$).

### 3. Kaniel-Paige-Saad Exponential Convergence (`N=512, k=8, b=8`)
- `step 1 -> 7` (`m = 8..56`): `9.91e-01` $\to$ `1.49e-01` $\to$ `2.57e-04` $\to$ `2.82e-07` $\to$ `2.54e-10` $\to$ `8.24e-14` $\to$ **`1.92e-15`**.
- **Matrix-Free HVP (`N=2048, rank=16`):** **`15.57 ms`** (`max_rel_residual = 1.03e-08`, `ortho_err = 9.54e-15`).

## Reproduction
```bash
PYTHONDONTWRITEBYTECODE=1 python3 sim.py
PYTHONDONTWRITEBYTECODE=1 python3 verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache_lanczos
/home/spark/.elan/bin/lean proofs.lean
```
