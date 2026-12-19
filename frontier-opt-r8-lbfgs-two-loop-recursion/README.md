# Frontier Optimization Lab R8: Nocedal's $O(m d)$ Two-Loop L-BFGS Recursion

Formal verification (pure Lean 4 `Init`) and numerical benchmark of **Nocedal's $O(m d)$ two-loop L-BFGS recursion** (Nocedal 1980; Nocedal & Wright, Algorithm 7.4), proving and measuring exact algebraic equivalence with explicit $O(d^2)$ dense BFGS inverse-Hessian formation while eliminating $O(d^2)$ matrix storage, updates, and matrix-vector products.

## Core Algebraic Identity

Given an initial inverse-Hessian approximation $H_0 = \gamma_k I_d$ and the $m$ most recent curvature pairs $(s_i, y_i)$ with $\rho_i = 1 / (s_i^T y_i)$, the explicit BFGS inverse-Hessian recursion is:

$$V_i = I - \rho_i y_i s_i^T, \qquad H_{i+1} = V_i^T H_i V_i + \rho_i s_i s_i^T.$$

Applying $H_{i+1}$ directly to any vector $q \in \mathbb{R}^d$ factors without ever forming $H_{i+1}$:

1. **Backward pass (newest $\to$ oldest):**
   $$\alpha_i = \rho_i (s_i^T q), \qquad q \leftarrow V_i q = q - \alpha_i y_i.$$
2. **Base scaling:**
   $$r = H_0 q = \gamma_k q.$$
3. **Forward pass (oldest $\to$ newest):**
   $$\beta_i = \rho_i (y_i^T r), \qquad r \leftarrow V_i^T r + \alpha_i s_i = r + (\alpha_i - \beta_i) s_i.$$

The search direction is $p_k = -r = -H_k g_k$, requiring only $2m$ dot products and $2m$ vector `axpy`s ($8 m d + d$ scalar FLOPs / $4 m d$ FMAs) and $2 m d$ stored scalars.

## Formal Verification (`proofs.lean`)

Pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms). Compiles cleanly with `/home/spark/.elan/bin/lean proofs.lean`.

**14 formal theorems verified:**
1. `dot_comm` — Inner product symmetry $u^T v = v^T u$.
2. `bfgs_single_step_two_loop_equiv` — Exact single-step equivalence between dense $V^T H V + \rho s s^T$ applied to $q$ and one Nocedal two-loop step for arbitrary dimension $n$.
3. `nocedal_two_loop_exact_equivalence` — Exact multi-step equivalence for arbitrary dimension $n$ and arbitrary history length $m$ by structural induction.
4. `two_loop_zero_history_identity` — $m = 0$ reduces exactly to scaled steepest descent $\gamma q$.
5. `two_loop_search_direction_negation` — $p_k = -\text{twoLoop}(g) = H_k(-g)$.
6. `bfgs_preserves_symmetry` — $u^T H_{k+1} v = v^T H_{k+1} u$ whenever $H_k$ is symmetric.
7. `bfgs_cleared_quad_form` — Exact denominator-cleared quadratic form $x^T ((s^T y)^2 H_{k+1}) x = u^T H u + (s^T y)(s^T x)^2$.
8. `bfgs_preserves_posdef` — Curvature condition $s^T y > 0$ strictly preserves positive-definiteness of $H_{k+1}$.
9. `bfgs_descent_direction` — Positive-definiteness guarantees strict descent $p_k^T g_k < 0$ for any $g_k \ne 0$.
10. `bfgs_secant_equation_exact` — Exact secant identity $((s^T y)^2 H_{k+1}) y = (s^T y)^2 s$ (i.e., $H_{k+1} y = s$).
11. `lbfgs_memory_strict_reduction` — $m \cdot 2 d < d^2$ whenever $2m < d$ and $d > 0$.
12. `lbfgs_flop_strict_reduction` — $4 m d < 2 d^2$ whenever $2m < d$ and $d > 0$.
13. `lbfgs_full_step_flop_dominance` — $4 m d + d < 8 d^2$ for all $m < d$, $d \ge 1$.
14. `lbfgs_memory_compression_ratio` — Exact $k\times$ memory compression when $d = k(2m)$.

## Verified Numerical Results (`sim.py`, $m = 10$, seed `42`)

### Search-Direction Equivalence, Memory, FLOPs & Wall-Clock Speedup

| Dimension $d$ | Relative Error vs. Dense $H_k g_k$ | Max Abs Error | Memory Reduction (FP64) | Step FLOP Reduction | Two-Loop (ms) | Dense BFGS Step (ms) | Wall-Clock Speedup |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **256** | `4.37e-16` | `1.25e-16` | **12.78x** (41 KB vs 524 KB) | **31.60x** | 0.0344 | 0.7233 | **21.0x** |
| **1024** | `8.13e-16` | `1.53e-16` | **51.18x** (164 KB vs 8.39 MB) | **126.42x** | 0.0458 | 17.2245 | **376.4x** |
| **2048** | `1.04e-15` | `2.22e-16` | **102.38x** (328 KB vs 33.55 MB) | **252.84x** | 0.1214 | 84.2150 | **693.7x** |

### Full Optimization Benchmarks ($m = 10$)
- **Ill-Conditioned Quadratic ($d = 256, \kappa = 10^4$, 1400 iters):** BB-scaled L-BFGS reaches $\|g\| = 3.13 \times 10^{-5}$ (`max_dense_dir_err = 2.30e-17`, 100% descent steps), outperforming unscaled $H_0 = I$ ($\|g\| = 1.36 \times 10^{-3}$) by **$43\times$**.
- **L2-Regularized Logistic Regression ($n = 512, \lambda = 10^{-2}$):**
  - $d = 256$: converged in **22 iters**, $\|g\| = 2.74 \times 10^{-8}$ (`max_dense_dir_err < 1e-12`).
  - $d = 1024$: converged in **14 iters**, $\|g\| = 7.98 \times 10^{-8}$.
  - $d = 2048$: converged in **12 iters**, $\|g\| = 4.84 \times 10^{-8}$.

## How to Run & Verify

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
