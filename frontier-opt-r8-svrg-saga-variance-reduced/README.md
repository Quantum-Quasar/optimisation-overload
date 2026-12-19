# SVRG & SAGA Variance-Reduced Stochastic Gradient Optimization

**Lab:** `frontier-opt-r8-svrg-saga-variance-reduced`

Eliminates the $\mathcal{O}(1/k)$ SGD gradient-variance floor via unbiased control variates:
$$v_t = \nabla f_{i_t}(w_t) - \nabla f_{i_t}(\tilde{w}) + \tilde{\mu}, \qquad \tilde{\mu} = \frac{1}{n}\sum_{j=1}^n \nabla f_j(\tilde{w}),$$
collapsing gradient-oracle complexity for $\mu$-strongly convex, $L$-smooth finite sums from Full-Batch GD's $\mathcal{O}(n \kappa \log(1/\epsilon))$ to $\mathcal{O}((n + \kappa)\log(1/\epsilon))$ with exact linear convergence to machine precision.

---

## 1. Formal Verification (`proofs.lean`)

`proofs.lean` compiles cleanly in pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`) with **12 formal theorems**:

| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| 1 | `sumRange_add` | Finite-sum additivity over `Int` |
| 2 | `sumRange_sub` | Finite-sum subtraction over `Int` |
| 3 | `sumRange_const` | Constant finite sum equals `n * c` |
| 4 | `svrg_saga_unbiased_exact` | Exact unbiasedness: $\mathbb{E}[v_t] = \nabla F(w_t)$ over uniform finite sums |
| 5 | `svrg_zero_variance_fixed_point` | At $w_t = \tilde{w} = w^*$ with $\sum_j \nabla f_j(w^*) = 0$, every sample estimator satisfies $v_i = 0$ |
| 6 | `svrg_fixed_point_sum_sq_zero` | Exact zero total squared norm (zero variance) of SVRG/SAGA at $w^*$ |
| 7 | `variance_decomposition_exact` | Exact finite-sample identity $\mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$ |
| 8 | `variance_nonnegative_and_second_moment_bound` | $\mathrm{Var}(X) \ge 0$ and $(\mathbb{E}[X])^2 \le \mathbb{E}[X^2]$ for all $n \ge 1$ |
| 9 | `saga_incremental_table_update_exact` | Exact $\mathcal{O}(1)$ SAGA table-mean update when replacing entry $k < n$ |
| 10 | `oracle_complexity_collapse_strict` | Strict oracle collapse: $n + \kappa < n \cdot \kappa$ for $n \ge 2, \kappa \ge 3$ |
| 11 | `svrg_epoch_oracle_cost_exact` | One SVRG epoch ($n + 2m$ evals) strictly beats $m$ Full-Batch GD steps ($m \cdot n$) |
| 12 | `saga_memory_vs_svrg_snapshot_bound` | SVRG snapshot memory ($2d$) is strictly smaller than SAGA table memory ($n d$) for $n \ge 3, d \ge 1$ |

---

## 2. Empirical Benchmarks (`sim.py`)

### Strongly Convex Ridge Regression ($n = 3000, d = 64, \lambda = 10^{-3}, \kappa_{\text{full}} = 350.0$)

| Optimizer | Reached $10^{-8}$? | Gradient Evals (Passes) | Speedup vs GD | Final Subopt | Estimator Variance (Init $\to$ Final) | Aux Memory |
|-----------|--------------------|-------------------------|---------------|--------------|----------------------------------------|------------|
| Full-Batch GD | Yes | 1,755,000 (585.0) | 1.00x | `9.83e-09` | `7.30e+00 -> 0.00e+00` | 0 floats |
| SGD (Constant Step) | No | 240,000 (80.0) | N/A | `9.23e-03` | `7.30e+00 -> 6.55e-01` | 0 floats |
| SGD (Diminishing $O(1/k)$) | No | 240,000 (80.0) | N/A | `9.55e-04` | `7.30e+00 -> 5.79e-01` | 0 floats |
| **SVRG [Ours]** | **Yes** | **135,000 (45.0)** | **13.00x** | `3.85e-09` | `7.30e+00 -> 3.43e-07` | **128 floats** ($2d$) |
| **SAGA [Ours]** | **Yes** | **66,000 (22.0)** | **26.59x** | `6.28e-09` | `7.30e+00 -> 4.81e-07` | 192,000 floats ($nd$) |

*SAGA incremental running-mean drift vs exact table mean: `1.40e-15`.*

### L2-Regularized Logistic Regression ($n = 2000, d = 64, \lambda = 5 \times 10^{-4}, \kappa_{\text{full}} = 198.5$)

| Optimizer | Reached $10^{-8}$? | Gradient Evals (Passes) | Speedup vs GD | Final Subopt | Estimator Variance (Init $\to$ Final) | Aux Memory |
|-----------|--------------------|-------------------------|---------------|--------------|----------------------------------------|------------|
| Full-Batch GD | Yes | 946,000 (473.0) | 1.00x | `9.89e-09` | `1.43e+00 -> 0.00e+00` | 0 floats |
| SGD (Constant Step) | No | 160,000 (80.0) | N/A | `6.18e-02` | `1.43e+00 -> 1.18e+00` | 0 floats |
| SGD (Diminishing $O(1/k)$) | No | 160,000 (80.0) | N/A | `5.86e-03` | `1.43e+00 -> 1.07e+00` | 0 floats |
| **SVRG [Ours]** | **Yes** | **80,000 (40.0)** | **11.82x** | `5.88e-09` | `1.43e+00 -> 8.18e-08` | **128 floats** ($2d$) |
| **SAGA [Ours]** | **Yes** | **40,000 (20.0)** | **23.65x** | `2.47e-09` | `1.43e+00 -> 6.06e-08` | 128,000 floats ($nd$) |

*SAGA incremental running-mean drift vs exact table mean: `7.21e-17`.*

---

## 3. Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
