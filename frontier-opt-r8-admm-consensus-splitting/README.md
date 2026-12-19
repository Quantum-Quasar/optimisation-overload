# ADMM Operator Splitting: Cholesky-Cached Solves & Distributed Consensus

Decouples smooth quadratic objectives $f(x) = \frac{1}{2}\|Ax - b\|_2^2$ from non-smooth regularizers/constraints $g(z)$ (L1 sparsity, discrete uniform quantization) via **Alternating Direction Method of Multipliers (ADMM)**:
$$x^{k+1} = (A^T A + \rho I)^{-1}\!\left(A^T b + \rho(z^k - u^k)\right), \qquad z^{k+1} = \operatorname{prox}_{g/\rho}(x^{k+1} + u^k), \qquad u^{k+1} = u^k + x^{k+1} - z^{k+1}.$$

## Key Algorithmic Wins

1. **Cholesky-Cached $O(d^2)$ Iterations:** Because $A^T A + \rho I$ is symmetric positive definite and constant for fixed $\rho$, computing its Cholesky factorization $L L^T = A^T A + \rho I$ **once** ($O(d^3)$) reduces every subsequent $x$-update to two $O(d^2)$ triangular solves (`cho_solve`), eliminating $(K-1)$ cubic factorizations.
2. **Closed-Form Proximal Operators (Zero Inner Loops):** L1 regularization reduces to closed-form soft-thresholding $S_{\lambda/\rho}(x + u)$, and discrete weight quantization reduces to exact grid projection $Q_\Delta(x + u)$.
3. **Distributed Consensus ADMM ($P$ Workers):** Each worker $i$ caches its own local Cholesky factor for shard $(A_i, b_i)$, while the coordinator averages $\bar{x} = \frac{1}{P}\sum_i (x_i + u_i)$ (the exact quadratic minimizer) and applies the proximal map once per round.

## Verified Headline Metrics (`python3 sim.py`)

### 1. Centralized Lasso ($m=180, d=320, K=120$ iterations)

| Method | Objective | KKT Violation | Primal Res $\|r\|_2$ | Dual Res $\|s\|_2$ | Factorizations | Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`admm_cholesky_cached` ($\rho=1$)** | **5.8320** | **`7.73e-13`** | **`5.07e-12`** | **`4.58e-13`** | **1** | **36.25 ms** |
| `admm_uncached_naive` ($\rho=1$) | 5.8320 | `7.72e-13` | `5.07e-12` | `4.58e-13` | 120 | 414.91 ms (**11.45× slower**) |
| **`admm_adaptive_rho` (from $\rho=500$)** | **5.8320** | **`3.20e-12`** | **`2.42e-12`** | **`7.36e-12`** | **9** | **36.76 ms** |
| `admm_cholesky_cached` (fixed $\rho=500$) | 9.3586 | `9.99e-01` | `8.52e-06` | `2.83e+00` | 1 | 25.84 ms (stalled) |
| `subgradient_descent` ($K=600$) | 5.8920 | `4.81e-01` | — | — | 0 | 24.82 ms (stalled) |

- Exact numerical parity between cached and uncached ADMM: $\max |x_{\text{cached}} - x_{\text{uncached}}| = \mathbf{1.55 \times 10^{-15}}$.

### 2. Distributed Consensus ADMM ($P=8$ Workers)

| Workload | Objective / Loss | Reference / Baseline | Convergence / Gain |
| :--- | ---: | ---: | :--- |
| Consensus L1 Lasso ($m=256, d=96$) | **3.9717** | Centralized `3.9717` | Rel err **`9.39e-08`**, $r = 4.47 \times 10^{-9}$, $s = 7.01 \times 10^{-8}$ |
| Consensus Quantized Regression ($\Delta=0.5$) | **4.0145** | Naive OLS round `4.5977` | **1.15× lower MSE** on identical discrete grid |

## Formal Lean 4 Proofs (`proofs.lean`)

**18 pure Lean 4 `Init` theorems** (**0 `Mathlib`**, **0 `sorry`**, **0 custom `axiom`s**) in namespace `AdmmOperatorSplitting`:
- **Soft-Thresholding Proximal Operator (7 theorems):** `softThresh_zero_band`, `softThresh_pos_shrink`, `softThresh_neg_shrink`, `softThresh_odd`, `softThresh_abs_le`, `softThresh_nonexpansive`, and **`softThresh_exact_prox_optimality`** (proving $S_\kappa(v)$ globally minimizes $(z-v)^2 + 2\kappa|z|$).
- **Primal/Dual Residuals & KKT Optimality (3 theorems):** `primal_residual_zero_iff`, `dual_residual_zero_iff`, and **`admm_kkt_optimality_at_zero_residuals`**.
- **Cholesky Cache Amortization (3 theorems):** `cholesky_cached_beats_uncached`, `cholesky_amortized_savings_exact`, and **`cholesky_cached_lt_K_factorizations`**.
- **Distributed Consensus Averaging Optimality (5 theorems):** `sumFin_add`, `sumFin_const`, `sumFin_mul_right`, **`consensus_parallel_axis_identity`**, and **`consensus_mean_exact_minimizer`**.

## Reproduction Commands

```bash
# 1. Verify all 18 Lean 4 Init theorems
/home/spark/.elan/bin/lean proofs.lean

# 2. Run simulator benchmarks
python3 sim.py

# 3. Run standalone verification suite (exits 0)
python3 verify.py

# 4. Run pytest suite (9 tests)
python3 -m pytest -q
```
