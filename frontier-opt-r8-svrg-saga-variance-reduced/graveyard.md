# Graveyard: `[NOT PROMISING]` Regimes & Failure Modes

This graveyard documents the exact algorithmic bottlenecks and memory/compute trade-offs encountered in finite-sum strongly convex optimization.

---

## 1. `[NOT PROMISING]` Constant-Step SGD for High-Precision Convergence
- **Mechanism:** Updates $w_{t+1} = w_t - \eta \nabla f_{i_t}(w_t)$ with fixed $\eta = \frac{1}{4 L_{\max}}$.
- **Why it breaks (`breaks_at`):** Even at the exact global optimum $w^*$, individual sample gradients do not vanish ($\nabla f_i(w^*) \neq 0$, only $\frac{1}{n}\sum_i \nabla f_i(w^*) = 0$). The estimator retains a permanent irreducible variance floor $\sigma_*^2 = \frac{1}{n}\sum_i \|\nabla f_i(w^*)\|^2 > 0$, locking suboptimality at $\mathcal{O}(\eta \sigma_*^2 / \mu)$ indefinitely.
- **Measured failure:**
  - Ridge ($n=3000, d=64$): stalls at `9.23e-03` suboptimality after `240,000` evals (`80` passes) with residual variance `6.55e-01` (never reaches `1e-8`).
  - Logistic ($n=2000, d=64$): stalls at `6.18e-02` suboptimality after `160,000` evals (`80` passes) with residual variance `1.18e+00`.

## 2. `[NOT PROMISING]` Diminishing-Step SGD ($\eta_t = \mathcal{O}(1/(\mu t))$)
- **Mechanism:** Forces variance to vanish by shrinking step size $\eta_t \to 0$.
- **Why it breaks (`breaks_at`):** Shrinking $\eta_t$ collapses the convergence rate from exponential (linear) $\mathcal{O}(\log(1/\epsilon))$ to sublinear $\mathcal{O}(1/(\mu \epsilon))$. Reaching $\epsilon = 10^{-8}$ requires $\Theta(10^8)$ stochastic steps — orders of magnitude slower than even Full-Batch GD.
- **Measured failure:**
  - Ridge ($n=3000, d=64$): stalls at `9.55e-04` after `80` passes (`240,000` evals), with gradient variance still `5.79e-01`.
  - Logistic ($n=2000, d=64$): stalls at `5.86e-03` after `80` passes (`160,000` evals), with gradient variance still `1.07e+00`.

## 3. `[NOT PROMISING]` Full-Batch Gradient Descent on Ill-Conditioned Large-$n$ ERM
- **Mechanism:** Evaluates all $n$ sample gradients per step to eliminate variance completely.
- **Why it breaks (`breaks_at`):** Multiplicative oracle complexity $\mathcal{O}(n \kappa_{\text{full}} \log(1/\epsilon))$ scales with the product $n \cdot \kappa$ rather than the sum $n + \kappa$ (formalized in Lean 4 Theorem 10: `n + kappa < n * kappa`).
- **Measured slowdown:**
  - Ridge ($\kappa_{\text{full}} = 350.0$): requires `1,755,000` gradient evals (`585.0` passes) to hit `1e-8` — **`13.00x` slower than SVRG** and **`26.59x` slower than SAGA**.
  - Logistic ($\kappa_{\text{full}} = 198.5$): requires `946,000` gradient evals (`473.0` passes) to hit `1e-8` — **`11.82x` slower than SVRG** and **`23.65x` slower than SAGA**.

## 4. `[TRADE-OFF]` SAGA $O(n d)$ Gradient Table vs SVRG $O(2 d)$ Snapshot Memory
- **Mechanism:** SAGA avoids SVRG's periodic full-gradient snapshot pass and double sample-gradient evaluation by caching the most recent gradient $\nabla f_i(\phi_i) \in \mathbb{R}^d$ for every sample $i \in \{1,\dots,n\}$ (`O(n d)` floats).
- **Where SAGA breaks (`breaks_at`):** For high-dimensional dense models (e.g., $d \ge 10^6$, $n \ge 10^5$) where storing $n$ full gradients ($n \cdot d$ floats) exceeds RAM/HBM, SAGA is infeasible unless gradients are rank-1 scalars (as in generalized linear models where storing a single scalar $\alpha_i \in \mathbb{R}$ per sample suffices).
- **Measured trade-off (Lean 4 Theorem 12: `2 * d < n * d`):**
  - Ridge ($n=3000, d=64$): SAGA uses **`192,000` floats** (`1,500x` more auxiliary memory than SVRG's **`128` floats**), buying a **`2.05x`** oracle-cost reduction over SVRG (`66,000` vs `135,000` evals).
  - Logistic ($n=2000, d=64$): SAGA uses **`128,000` floats** (`1,000x` SVRG's **`128` floats**), buying a **`2.00x`** oracle-cost reduction over SVRG (`40,000` vs `80,000` evals).
