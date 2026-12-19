# Formal Proofs: GPTQ Cholesky Damping & Hessian Inverse Stability Under Low-Rank Calibration

All 10 theorems below are machine-checked in pure Lean 4.36.0 core (`gptq-cholesky-damping-hessian/proofs.lean`, `Init` only, zero `Mathlib`, zero custom axioms, zero `sorry`).

## 1. SPD Guarantee & Condition Number Bounds
For a calibration Hessian $H = \frac{2}{N} X X^T \succeq 0$ and Tikhonov damping $H_\lambda = H + \lambda I$:
- **`damping_strictly_positive_eigenvalue`**: For every eigenvalue $s \ge 0$ and $\lambda > 0$, $s + \lambda > 0$, certifying strict positive definiteness and Cholesky factorizability.
- **`damped_condition_bound_monotone`** & **`larger_damping_tightens_cond_bound`**: Proves $\kappa(H_\lambda) = \frac{s_{\max} + \lambda}{s_{\min} + \lambda} \le \frac{s_{\max} + \lambda}{\lambda}$ and shows increasing $\lambda_1 \le \lambda_2$ monotonically tightens the worst-case condition bound.
- **`gershgorin_diagonal_dominance`**: Certifies strict diagonal positivity when $d_{ii} \ge \lambda$ and off-diagonal row sum $< \lambda$.
- **`relative_damping_scale_invariant`**: Scaling $H$ and $\lambda = \alpha\,\bar{h}$ by any $k > 0$ preserves $(s_{\max} + \lambda)/\lambda$ identically.

## 2. Low-Rank Calibration & Sherman-Morrison-Woodbury Exactness
When calibration sample count $N < d$ (the input feature dimension):
- **`low_rank_calibration_nullity_pos`** & **`effective_rank_strictly_deficient`**: Proves $\operatorname{nullity}(H) \ge d - N \ge 1$ and $r_{\text{eff}} \le N < d$, proving why un-damped Cholesky (`D1`) is mathematically guaranteed to be singular.
- **`woodbury_scalar_identity`**: Exact algebraic core of the Sherman-Morrison-Woodbury identity $(\lambda I_d + U U^T)^{-1} = \lambda^{-1} I_d - \lambda^{-2} U (I_N + \lambda^{-1} U^T U)^{-1} U^T$ cleared of denominators.
- **`woodbury_flop_advantage_12x`**: At $N = 32, d = 128$, Woodbury's $O(N^3 + N^2 d) = 163{,}840$ ops is strictly $> 12\times$ cheaper than dense $O(d^3) = 2{,}097{,}152$ Cholesky.
- **`obq_quadratic_compensation_expansion`**: Exact 1D quadratic expansion of OBQ/GPTQ sequential column error feedback, explaining why over-damping (`D2`) forfeits off-diagonal error cancellation.
