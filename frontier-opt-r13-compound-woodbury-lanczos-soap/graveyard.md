# Graveyard: Failed & Bottlenecked Second-Order Optimization Designs

## 1. Full-Hessian $O((m n)^2)$ Materialization (Immediate OOM)
- **Attempt:** Forming and inverting the full parameter Hessian $H \in \mathbb{R}^{(mn) \times (mn)}$ for a single $m \times n$ weight matrix.
- **Why it fails:** Even for a tiny `128 x 128` layer ($16,384$ parameters), the full Hessian requires $(mn)^2 = 268,435,456$ float64 entries (**`2.15 GB` for one 128×128 layer!**) and $O((mn)^3) \approx 4.4 \times 10^{12}$ FLOPs per inversion.
- **Even Kronecker-factored Naive Dense 2nd-Order (`m^2 + n^2 + mn = 49,152` floats):** Still consumes **`7.68x` more memory** than our compounded super-optimizer (`6,400` floats) and runs **`40.66x` slower per step** (`47.14 ms/step` vs `1.16 ms/step`) due to dense $O(m^3 + n^3)$ eigendecompositions.

## 2. Full-SVD GaLore Subspace Refresh Bottleneck
- **Attempt:** Refreshing the GaLore projector $P \in \mathbb{R}^{m \times r}$ using full `np.linalg.svd(G)` ($O(m n \min(m, n))$) as in vanilla `GaLore-Adam (Full SVD)`.
- **Why it is suboptimal:** Full SVD computes all $\min(m, n)$ singular vectors only to discard the bottom $m - r$ (`112 / 128 = 87.5%` wasted work).
- **Measured impact in `sim.py` (`128 x 128, r = 16`):**
  - Full SVD (`np.linalg.svd`): `8.80–17.59 ms` per refresh; `GaLore-Adam (Full SVD)` spends **`17.42 ms/step`** amortized and only reaches loss `2.32e-02` (diagonal Adam inside the subspace fails to decouple correlated off-diagonal curvature).
  - **Block-Lanczos (`block_lanczos_top_r`, 2 Krylov steps):** **`0.65–0.80 ms`** per refresh (**`10.9x–27.3x` faster** than full SVD) while capturing **`99.999%`** of the top-`r` singular energy.

## 3. Naive Un-Damped Woodbury Singularity ($\lambda = 0$ or $\lambda < \lambda_{\text{tail}}$)
- **Attempt:** Applying Woodbury to a pure rank-$r$ curvature estimate $U^T U$ with $\lambda = 0$ (un-damped), or choosing $\lambda$ far below the unmodeled tail eigenvalues $\lambda_{\text{tail}}$ of $H_R$ (e.g., $\lambda_r = 0.015$ when $\lambda_{\text{tail}} = 0.05$).
- **Why it fails:**
  1. At $\lambda = 0$, $U^T U \in \mathbb{R}^{n \times n}$ has rank $r < n$ and is strictly singular (zero inverse, infinite condition number; explicitly rejected in `woodbury_inverse_matrix`).
  2. When $\lambda_r < \lambda_{\text{tail}}$ (`0.015 < 0.05`), the Woodbury inverse over-amplifies unmodeled tail directions by $\lambda_{\text{tail}} / \lambda_r = 3.33\times$, driving the iteration spectral radius $|1 - \eta \cdot 3.33| > 1$ and causing catastrophic divergence (`loss = 3.24e+50` observed during ablation!).
- **Resolution:** Set $\lambda_r$ to the tail spectral floor ($\lambda_r = 0.05 \ge \lambda_{\text{tail}}$) so all eigenvalues of $(\lambda_r I_n + U^T U)^{-1} H_R$ lie strictly in $(0, 1]$, guaranteeing monotone geometric contraction and exact `4.31e-12` Woodbury inverse parity.
