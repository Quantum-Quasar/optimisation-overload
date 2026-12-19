# Graveyard — Rejected & Failed Second-Order Preconditioner Designs

Every failure mode below was verified directly in `sim.py` (`seed = 42`) and formally bounded in `proofs.lean`.

## 1. `[NOT PROMISING]` Unclipped Diagonal Newton on Non-Convex Landscapes & Saddle Points
- **Idea:** Apply the raw diagonal Newton update $u_i = g_i / H_{ii}$ without a positive curvature floor $\max(h_i, \varepsilon)$ or elementwise clipping $\text{clip}(\cdot, -\rho, \rho)$.
- **Why it fails:** Whenever a coordinate sits near a saddle point with negative curvature ($H_{ii} < 0$), dividing by $H_{ii}$ flips the descent direction into **gradient ascent**, actively pulling parameters *uphill* into the saddle point; near inflection points ($H_{ii} \to 0$), step size blows up as $1/|H_{ii}| \to \infty$.
- **`breaks_at`:** Breaks immediately at any **$H_{ii} \le 0$**: on `f(x, y) = 0.25 x^4 - 0.5 x^2 + 50 y^2` starting at `(0.05, 1.0)` ($H_{xx} = -0.9925$), Unclipped Newton gets permanently trapped at the saddle `(x = 0.0000, loss = 0.0000)`, whereas Sophia (`max(h, 1e-4)` + `clip(..., -0.5, 0.5)`) keeps `|u| <= 0.500` and converges to the global minimum `(x = +0.9997, loss = -0.2499)`.

## 2. `[NOT PROMISING]` Per-Step Exact Diagonal Hessian Extraction (`O(d)` Basis HVPs / Step)
- **Idea:** Extract the exact diagonal $\text{diag}(H)$ every optimization step by running $d$ basis Hessian-vector products $e_i^\top (H e_i)$ for $i = 1, \dots, d$.
- **Why it fails:** Each HVP costs roughly $2\times$ a backward pass; running $d$ HVPs per step inflates per-iteration compute by $O(d)$, making it completely intractable for neural networks ($d \sim 10^6\text{--}10^{11}$).
- **`breaks_at`:** Breaks past **$d \ge 32$** (formally proved by `sophia_amortized_hvp_collapse` in `proofs.lean`): on `d = 256, steps = 600`, Exact-Diagonal-Newton executes **153,600 HVPs** vs. Sophia-H's **61 HVPs** (**`2,518×`** HVP overhead!).

## 3. `[NOT PROMISING]` Gaussian Probe Hutchinson Estimator ($z \sim \mathcal{N}(0, I)$) vs. Rademacher ($z \in \{-1, +1\}^d$)
- **Idea:** Use standard normal probes $z \sim \mathcal{N}(0, I)$ instead of Rademacher sign probes $z \in \{-1, +1\}^d$ in the Hutchinson estimator $z \odot (H z)$.
- **Why it fails:** Because $\mathbb{E}[z_i^4] = 3$ for Gaussian probes vs. $z_i^4 = 1$ identically for Rademacher probes, Gaussian Hutchinson adds an irreducible diagonal variance penalty of **$2 H_{ii}^2$** on every coordinate:
  $$\text{Var}_{\text{Gauss}}(\hat{h}_i) = 2 H_{ii}^2 + \sum_{j \ne i} H_{ij}^2 \quad \text{vs.} \quad \text{Var}_{\text{Rad}}(\hat{h}_i) = \sum_{j \ne i} H_{ij}^2$$
  In diagonally dominant or heterogeneous-curvature landscapes ($H_{ii} \in [10^{-2}, 10^4]$), the $2 H_{ii}^2$ term overwhelms the estimator with massive noise even when $H$ is purely diagonal!
- **`breaks_at`:** Breaks on **any diagonal or diagonally dominant Hessian** (verified by `rademacher_zero_variance_on_diagonal` in `proofs.lean`): on `d = 64` (`diag` spanning `0.1..100`), Rademacher achieves **`0.0` (`6.57e-25`) variance** on diagonal $H$ vs. Gaussian's **`1.59e+03`**, and **`208×` lower variance** on dense $H$ (`7.63` vs. `1.59e+03`).
