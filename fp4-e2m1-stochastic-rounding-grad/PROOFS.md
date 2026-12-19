# Formal Proofs: FP4 E2M1 Stochastic Rounding Variance Bounds for Backward Gradient Accumulation

All 10 theorems below are machine-checked in pure Lean 4.36.0 core (`fp4-e2m1-stochastic-rounding-grad/proofs.lean`, `Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms).

## 1. OCP MXFP4 / Blackwell FP4 E2M1 Format Properties
- **`fp4_e2m1_cardinality`**: Exact $2^4 = 16$ bit patterns (`8` non-negative + `8` negative).
- **`fp4_e2m1_grid_strictly_increasing`**: The 8 non-negative values $\{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0\}$ (scaled by 2: $\{0, 1, 2, 3, 4, 6, 8, 12\}$) are strictly increasing with maximum $6.0$.
- **`e2m1_bin_widths_bounded`**: Every adjacent scaled bin width $\Delta_i \in \{1, 2, 4\}$ satisfies $\Delta_i \le 4$ (real bin width $\le 2.0$).
- **`mxfp4_block32_rate_and_compression`**: Microscaled $B = 32$ FP4 E2M1 with an 8-bit E8M0 shared exponent uses exact $4.25$ bits/element ($4 \cdot 32 + 8 = 136$ bits per 32 elements), exceeding $3.7\times$ compression vs FP16.

## 2. Exact Unbiasedness & Tight Quarter-Bin-Width Variance Bound
For any $x \in [q_0, q_1]$ with bin width $\Delta = q_1 - q_0$ and $p = (x - q_0)/\Delta$:
- **`sr_unbiasedness_exact`**: Cleared of denominators over `Int`: $(q_1 - x) q_0 + (x - q_0) q_1 = (q_1 - q_0) x$, proving $\mathbb{E}[\operatorname{SR}(x)] = x$ identically.
- **`sr_variance_quarter_bound`**: Unconditional integer inequality $4(x - q_0)(q_1 - x) \le (q_1 - q_0)^2$, proving $\operatorname{Var}(\operatorname{SR}(x)) = (x - q_0)(q_1 - x) \le \Delta^2 / 4$.
- **`sr_variance_zero_at_endpoints`** & **`sr_variance_tight_at_midpoint`**: Variance vanishes at $x \in \{q_0, q_1\}$ and attains exact equality $\Delta^2 / 4$ at the midpoint $2x = q_0 + q_1$.

## 3. Outlier Quadratic Variance Blowup
- **`outlier_scale_variance_quadratic_blowup`** & **`outlier_20x_variance_400x_blowup`**: Inflating bin width $\Delta$ by an outlier factor $k$ multiplies the variance bound $\Delta^2 / 4$ by $k^2$ ($20^2 = 400\times$ at $k = 20$), explaining why per-tensor SR (`D2`) collapses under gradient spikes.
