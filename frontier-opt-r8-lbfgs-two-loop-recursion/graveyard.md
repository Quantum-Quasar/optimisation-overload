# Graveyard: Failed & Naive Quasi-Newton Approaches

This ledger records naive or unguarded inverse-Hessian schemes that break down in memory, compute, or numerical stability compared to Nocedal's safeguarded $O(m d)$ two-loop L-BFGS recursion.

---

### 1. `[NOT PROMISING]` Explicit Dense BFGS Inverse-Hessian Formation ($O(d^2)$ Storage & $O(d^2)$ Updates)
- **Idea:** Maintain and update the full $d \times d$ inverse Hessian $H_k$ explicitly via $H_{k+1} = V_k^T H_k V_k + \rho_k s_k s_k^T$ (or its expanded rank-2 form) and compute $p_k = -H_k g_k$.
- **Why It Breaks:**
  - **Memory wall:** Storing $H_k$ in FP64 requires $8 d^2$ bytes ($33.55\text{ MB}$ at $d = 2048$, and $>80\text{ GB}$ at $d = 100{,}000$), whereas two-loop L-BFGS with $m = 10$ requires only $(2 m d + m) \times 8$ bytes ($327.8\text{ KB}$ at $d = 2048$ — a **$102.38\times$** memory reduction).
  - **Compute & bandwidth wall:** Each dense step requires $\sim 10 d^2$ FLOPs ($41.94\text{ MFLOPs}$ at $d = 2048$) vs. $8 m d + d$ FLOPs ($165.9\text{ KFLOPs}$ — a **$252.84\times$** FLOP reduction).
- **`breaks_at`:** Strictly dominated in both memory and matvec FLOPs the instant $d > 2m$ (proven formally in Lean 4 Theorems 11 & 12: `lbfgs_memory_strict_reduction` and `lbfgs_flop_strict_reduction`). At $d = 2048, m = 10$, wall-clock latency is **$693\times$–$2039\times$ slower** than Nocedal's two-loop recursion while producing the exact same vector to `< 1.1e-15` relative error.

---

### 2. `[NOT PROMISING]` Unguarded L-BFGS Without Curvature Safeguard ($s_k^T y_k \le 0$)
- **Idea:** Push every $(s_k, y_k)$ pair into the two-loop history without verifying the curvature condition $s_k^T y_k > \epsilon \|s_k\| \|y_k\|$.
- **Why It Breaks:**
  - Positive-definiteness preservation of BFGS (`bfgs_preserves_posdef`, Lean 4 Theorem 8) strictly requires $s_k^T y_k > 0$.
  - When $s_k^T y_k = 0$, $\rho_k = 1 / (s_k^T y_k)$ produces `Inf`/`NaN` and corrupts the entire history buffer.
  - When $s_k^T y_k < 0$ (e.g., on non-convex saddle regions or an inexact Armijo-only step), $H_{k+1}$ loses positive-definiteness and produces an **ascent direction** ($p_k^T g_k > 0$), causing line search to stall or diverge (explicitly reproduced in `test_curvature_safeguard_prevents_ascent`).
- **`breaks_at`:** Any curvature pair with $s_k^T y_k \le 0$ (or numerically ill-conditioned $s_k^T y_k \le 10^{-12} \|s_k\| \|y_k\|$).
- **Fix:** Skip updating the $(s, y)$ history whenever $s_k^T y_k \le 10^{-12} \|s_k\| \|y_k\|$, and fall back to steepest descent $-g_k$ if $p_k^T g_k \ge 0$.

---

### 3. `[NOT PROMISING]` Unscaled Initial Inverse Hessian ($H_0 = I$, $\gamma_k = 1$) on Ill-Conditioned Objectives
- **Idea:** Fix $H_0^{(k)} = I_d$ instead of dynamically scaling $H_0^{(k)} = \gamma_k I_d$ with the Barzilai-Borwein spectral estimate $\gamma_k = \frac{s_{k-1}^T y_{k-1}}{y_{k-1}^T y_{k-1}}$.
- **Why It Breaks:**
  - On ill-conditioned problems ($\kappa = 10^4$), $H_0 = I$ injects eigenvalues that are off by up to $10^4\times$ on the subspace orthogonal to the last $m$ curvature pairs.
  - This forces excessive Armijo backtracking steps and severely degrades convergence speed.
- **`breaks_at`:** Condition number $\kappa \ge 10^3$ (or poor global objective scaling). On the $d = 256, \kappa = 10^4$ ill-conditioned quadratic (`sim.py`, $m = 10$, 1400 iterations), BB-scaled L-BFGS achieves $\|g\| = 3.13 \times 10^{-5}$ ($43\times$ smaller gradient norm than unscaled $H_0 = I$ at $\|g\| = 1.36 \times 10^{-3}$, and $40\times$ smaller already at iteration 150).

---

### 4. `[NOT PROMISING]` Direct $O(d^3)$ Matrix Triple-Product Evaluation ($V_k^T H_k V_k + \rho_k s_k s_k^T$)
- **Idea:** Literally translate the textbook matrix identity $H_{k+1} = (I - \rho_k s_k y_k^T) H_k (I - \rho_k y_k s_k^T) + \rho_k s_k s_k^T$ into two dense GEMM calls per update.
- **Why It Breaks:** Escalates per-update cost from $O(d^2)$ to $O(d^3)$ ($4 d^3$ FLOPs per curvature pair, i.e., $>34\text{ GFLOPs}$ per pair at $d = 2048$), making it unusable beyond toy dimensions ($d \le 128$). Useful solely as an algebraic ground-truth oracle for small-dimension unit verification (`explicit_dense_lbfgs_matrix_direct_vtv`).
