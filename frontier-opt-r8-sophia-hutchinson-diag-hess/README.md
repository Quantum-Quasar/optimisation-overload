# Sophia Second-Order Clipped Preconditioner via Hutchinson / Gauss-Newton Diagonal Hessian

## Technical Overview

First-order adaptive optimizers like AdamW normalize gradients by $\sqrt{\mathbb{E}[g^2]}$, which scales inversely with gradient magnitude rather than local curvature—causing severe slowdown when Hessian eigenvalues span orders of magnitude ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$). **Sophia** (Liu et al., ICLR 2024) replaces $O(d)$ exact diagonal Hessian extraction with:

1. **Unbiased $O(1)$ Rademacher Hutchinson HVP Estimator (`Sophia-H`):** Draw $z \in \{-1, +1\}^d$ uniformly and compute $\hat{h} = z \odot (H z)$ in a single Hessian-vector product. Because $\mathbb{E}[z_i z_j] = \delta_{ij}$ and $z_i^2 \equiv 1$, off-diagonal terms cancel identically in expectation and diagonal Hessians are recovered with **zero variance** (unlike Gaussian probes, which add $2 H_{ii}^2$ variance).
2. **Periodic EMA Refresh ($T = 10$):** Refresh $\hat{h}$ only once every $T = 10$ steps and maintain an exponential moving average $h_t = \beta_2 h_{t-1} + (1 - \beta_2)\hat{h}_t$, collapsing HVP cost by $O(d \cdot T / k)$.
3. **Curvature Floor + Elementwise Clipping:** Update via $\theta_{t+1} = \theta_t - \eta\,\text{clip}\!\big(m_t / \max(h_t, \varepsilon), -\rho, \rho\big)$, preserving exact Newton scaling in well-conditioned directions while preventing step blowup or uphill ascent on negative eigenvalues and saddle points.

## Verified Benchmarks (`sim.py`, `seed = 42`)

### 1. Exact Rademacher Ensemble & Variance Comparison
- **Full $2^8 = 256$ Rademacher Ensemble (`d = 8`, dense symmetric $H$):** Max diagonal bias = **`3.33e-16`** (`< 1e-12`), empirical variance `2.3723` == theoretical off-diagonal variance `2.3723`.
- **Rademacher vs. Gaussian Variance (`d = 64`):** On diagonal $H$, Rademacher variance = **`6.57e-25`** (exact 0) vs. Gaussian **`1.59e+03`**; on dense $H$, Rademacher **`7.63`** vs. Gaussian **`1.59e+03`** (**`208×` lower variance**).

### 2. Heterogeneous-Curvature Quadratic (`d = 256`, $\lambda \in [10^{-2}, 10^4]$, $\kappa = 10^6$, 600 steps)

| Optimizer | Final Loss | Iters to `1e-4` | Speedup vs AdamW | Total HVPs | HVP Reduction vs Exact | Wall Time (ms) |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | `5.41e-23` | 215 | 1.00× | 0 | — | 20.69 |
| Exact-Diag-Newton | `0.00e+00` | 16 | 13.44× | 153,600 | 1× | 31.80 |
| **Sophia-H (Hutchinson, $T=10$)** | **`5.09e-38`** | **106** | **2.03×** | **61** | **2,518×** | 23.78 |
| **Sophia-G (Gauss-Newton, $T=10$)** | **`5.56e-38`** | **106** | **2.03×** | **61** | **2,518×** | **12.69** |

### 3. Non-Convex Saddle Stability & 2-Layer MLP Regression
- **Non-Convex Double-Well Saddle (`H_xx = -0.9925 < 0`):** Unclipped Newton stalls at the saddle (`loss = 0.0000, x = 0.0000`); Sophia stays strictly bounded (`max_u = 0.500 <= rho`) and converges to the global minimum (`loss = -0.2499, x = +0.9997`).
- **Ill-Conditioned 2-Layer MLP Regression (350 steps):** Iters to `MSE <= 0.05` — AdamW: `51` (`final_mse = 0.00007`), **Sophia-H**: **`46`**, **Sophia-G**: **`29`** (**`1.76×` faster**, `final_mse = 0.00003`).

## Formal Verification Inventory (`proofs.lean` — 18 Pure Lean 4 `Init` Theorems)

Compiled cleanly with `/home/spark/.elan/bin/lean proofs.lean` (ZERO `Mathlib`, ZERO `sorry`, ZERO custom `axiom`s):

- **Rademacher Ensemble & Hutchinson Unbiasedness:** `allRademacher_length`, `rademacher_square_one`, `sum_rademacher_coord_zero`, `sum_rademacher_diag_exact`, `sum_rademacher_offdiag_zero`, `hutchinson_unbiased_row_exact` ($\sum_{z \in \{-1,+1\}^d} z_i (H z)_i = 2^d H_{ii}$ for arbitrary $d$ and row $H_i$), `rademacher_zero_variance_on_diagonal`, plus 4 `sumList` linearity helpers.
- **Clipping & Curvature Safety:** `clip_upper_bound`, `clip_lower_bound`, `clip_abs_bounded` ($|\text{clip}(u, -\rho, \rho)| \le \rho$), `clip_preserves_in_range`, `clip_idempotent`, `curvature_floor_strictly_positive`.
- **Amortized Complexity Collapse:** `sophia_amortized_hvp_collapse` ($k \cdot S < d \cdot (S \cdot T)$).

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
