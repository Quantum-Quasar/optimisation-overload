# Graveyard — Rejected Naive Designs for Non-Smooth & Consensus Optimization

All quantitative failure modes below are deterministically reproduced in `sim.py` and verified by `verify.py`.

---

## 1. `[NOT PROMISING]` Diminishing-Step Subgradient Descent (`subgradient_descent`)
- **Idea:** Optimize the composite objective $\frac{1}{2}\|Ax - b\|_2^2 + \lambda\|x\|_1$ directly with subgradient steps $x^{k+1} = x^k - \frac{\alpha_0}{\sqrt{k+1}}(A^T(Ax^k - b) + \lambda \operatorname{sign}(x^k))$, avoiding operator splitting and linear solves.
- **Why it breaks (`breaks_at`: any non-smooth L1 optimum requiring KKT precision $< 10^{-2}$):** Subgradient descent suffers $O(1/\sqrt{k})$ convergence and oscillates across the non-differentiable coordinate axes ($x_i = 0$) instead of snapping exact zeros via soft-thresholding.
- **Verified metrics ($m=180, d=320$, 600 iterations):** Stalls at objective `5.8920` (vs exact `5.8320`) with massive KKT violation **`4.81e-01`** (12 orders of magnitude worse than Cholesky-cached ADMM's **`7.73e-13`** in just 120 iterations).

## 2. `[NOT PROMISING]` Uncached Per-Step $O(d^3)$ Linear Solves (`admm_uncached_naive`)
- **Idea:** Run ADMM with `np.linalg.solve(A^T A + \rho I, rhs)` from scratch at every iteration $k = 1 \dots K$ rather than caching the Cholesky factorization $L L^T = A^T A + \rho I$.
- **Why it breaks (`breaks_at`: $K \ge 4$ iterations at $d \ge 64$, proven in Lean 4 theorem `cholesky_cached_lt_K_factorizations`):** Performs $K$ redundant $O(d^3)$ factorizations instead of $1$ factorization + $K$ $O(d^2)$ triangular solves, wasting $(K - 1) d^3$ FLOPs (`cholesky_amortized_savings_exact`).
- **Verified metrics ($d=320, K=120$):** `admm_uncached_naive` runs `120` factorizations in `414.91 ms` vs `admm_cholesky_cached` running `1` factorization in **`36.25 ms`** (**`11.45×` slower** for identical solution to `1.55e-15`).

## 3. `[NOT PROMISING]` Fixed Ill-Conditioned Penalty $\rho$ (`admm_cholesky_cached(rho=500)`)
- **Idea:** Keep a single fixed penalty $\rho = 500$ without residual-balancing adaptation, hoping to maximize Cholesky cache reuse.
- **Why it breaks (`breaks_at`: primal/dual residual ratio $> 10\times$ under mis-scaled $\rho$):** Over-penalizing $x = z$ drives the primal residual tiny (`8.52e-06`) while choking dual progress (`s = 2.83e+00`), stalling the objective at `9.3586` (`KKT = 9.99e-01`) after 120 iterations.
- **Verified rescue (`admm_adaptive_rho`):** Boyd residual balancing re-factorizes only `9` times out of `120` iterations (`36.76 ms` total), driving KKT violation down by 11 orders of magnitude to **`3.20e-12`** and recovering the exact optimum `5.8320`.

## 4. `[NOT PROMISING]` Naive Post-Training OLS Rounding (`naive_round_loss`)
- **Idea:** Solve unconstrained least squares $x_{\text{OLS}}$ and round weights directly onto the discrete quantization grid $\Delta \mathbb{Z}$ post-hoc.
- **Why it breaks (`breaks_at`: correlated feature columns under coarse quantization step $\Delta = 0.5$):** Independent coordinate rounding ignores cross-column error cancellation, incurring higher MSE (`4.5977`) than distributed consensus ADMM quantization (`4.0145`, **1.15× lower MSE** on the exact same discrete grid).
