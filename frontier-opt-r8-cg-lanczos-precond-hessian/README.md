# Matrix-Free Preconditioned Conjugate Gradient, Lanczos & Pearlmutter HVP

Solving Newton systems `H x = g` in **`O(k · r · d)`** time and **`O(d)`** working memory without ever materializing the `O(d^2)` Hessian matrix `H` or paying `O(d^3)` dense Cholesky factorization.

## Algebraic Foundation

1. **Pearlmutter Matrix-Free Hessian-Vector Product (HVP):** For a smooth regularized neural/Gauss-Newton objective `L(x) = 1/2 x^T diag(d_scale) x + 1/2 ||sqrt(w) ⊙ (U^T x)||^2 - g^T x`, the directional derivative of the gradient `H v = ∇(∇L(x)^T v) = d_scale ⊙ v + U (w ⊙ (U^T v))` executes in **`O(r · d)`** FLOPs and **`O(d)`** extra memory.
2. **Preconditioned Conjugate Gradient (PCG):** Applying a symmetric positive definite Jacobi/diagonal preconditioner `M = diag(H)` (computable matrix-free in `O(r · d)`) transforms the system via similarity `M^{-1/2} H M^{-1/2}`, preserving symmetry and SPD structure while collapsing the condition number `κ` and cutting Krylov iterations by `3×–9×`.
3. **Lanczos Tridiagonalization:** Builds an orthonormal Krylov basis `Q_m` matrix-free via `m` HVPs to form the symmetric tridiagonal projection `T_m = Q_m^T H Q_m`, extracting extremal Ritz eigenvalues and `κ(H)` vs `κ(M^{-1} H)` without ever forming `H`.
4. **Steihaug-Toint Truncated CG:** On non-convex (indefinite) Hessians where `p^T H p ≤ 0`, truncates the step to the trust-region boundary `||x + τ p|| = Δ`, guaranteeing strict descent on the quadratic model `Q(x) < 0`.

## Formal Verification (`proofs.lean`)

Pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`), verified via `/home/spark/.elan/bin/lean proofs.lean` (**14 main theorems**, 19 total verified `theorem` declarations):

| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| 1 | `dot_comm` | Inner product symmetry `u^T v = v^T u` |
| 2 | `dot_add_right` | Right additivity `u^T (v + w) = u^T v + u^T w` |
| 3 | `dot_smul_right` | Scalar linearity `u^T (c v) = c (u^T v)` |
| 4 | `dot_self_nonneg` | Non-negativity of squared norm `u^T u ≥ 0` |
| 5 | `quad_line_search_expansion` | Exact 1D quadratic expansion `Q2(x + α p) - Q2(x) = α^2 (p^T A p) - 2 α (p^T r)` |
| 6 | `cg_optimal_step_minimizes_quad` | Exact CG step `α* = (p^T r)/(p^T A p)` globally minimizes `Q(x + α p)` (`excess = (q α - g)^2 ≥ 0`) |
| 7 | `cg_residual_orthogonality` | Exact residual-direction orthogonality `r_{k+1}^T p_k = 0` |
| 8 | `cg_beta_preserves_A_conjugacy` | Exact `A`-conjugacy of consecutive search directions `p_{k+1}^T A p_k = 0` |
| 9 | `lanczos_projected_symmetry` | Projected Lanczos operator `Q^T A Q` is symmetric whenever `A` is symmetric |
| 10 | `precond_similarity_preserves_spd` | Preconditioner similarity `M^{-1/2} A M^{-1/2}` preserves symmetry and positive definiteness |
| 11 | `precond_cond_number_reduction` | Tighter preconditioned spectrum implies strict condition number reduction `κ(M^{-1} A) < κ(A)` |
| 12 | `complexity_collapse_flops` | FLOP collapse `k · c · d < d^3` whenever `k · c < d^2` |
| 13 | `memory_collapse_linear_vs_quadratic` | Memory collapse `m · d < d^2` (`O(d)` working vectors vs `O(d^2)` dense Hessian) |
| 14 | `steihaug_negative_curvature_descent` | For `p^T A p ≤ 0` and `p^T r > 0`, every `α > 0` strictly decreases `Q(x + α p)` |

## Verified Benchmark Results (`sim.py`)

Regularized neural-like HVP system (`H = diag(1..2500) + U diag(w) U^T`, `rank = 32`, `tol = 1e-11`, FP64):

| `d` | Dense Cholesky (ms) | Unprec CG (ms) | Jacobi-PCG (ms) | PCG Speedup vs Dense | CG Iters | PCG Iters | Iter Reduction | PCG Error vs Dense | Dense Mem (KB) | PCG Mem (KB) | Memory Collapse | `κ(H)` | `κ(M⁻¹H)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 7.70 | 4.49 | **0.97** | **7.92×** | 409 | **82** | **4.99×** | `2.87e-12` | 1,024.0 | **12.0** | **85.3×** | 1,417.3 | **151.5** |
| 1024 | 115.51 | 17.03 | **1.55** | **74.74×** | 600 | **75** | **8.00×** | `3.01e-12` | 16,384.0 | **48.0** | **341.3×** | 1,452.7 | **120.6** |
| 2048 | 1,019.71 | 16.65 | **1.95** | **522.38×** | 636 | **70** | **9.09×** | `3.22e-12` | 65,536.0 | **96.0** | **682.7×** | 1,528.5 | **107.6** |

- **Krylov Orthogonality (10-step window, `d = 256`):** `max A-orthogonality error = 5.17e-16`, `max residual-orthogonality error = 3.79e-16`.
- **Steihaug-CG Non-Convex Trust-Region (`d = 256`, `Δ = 5.0`):** detects negative curvature at iteration 2 (`truncated_neg_curv = True`), steps to `||x|| = 5.000000`, achieving strict descent `Q(x) = -297.74`.

## Reproduction

```bash
/home/spark/.elan/bin/lean frontier-opt-r8-cg-lanczos-precond-hessian/proofs.lean
PYTHONDONTWRITEBYTECODE=1 python3 frontier-opt-r8-cg-lanczos-precond-hessian/sim.py
PYTHONDONTWRITEBYTECODE=1 python3 frontier-opt-r8-cg-lanczos-precond-hessian/verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache frontier-opt-r8-cg-lanczos-precond-hessian/
```
