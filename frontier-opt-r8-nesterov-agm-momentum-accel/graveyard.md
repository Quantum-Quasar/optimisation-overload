# Graveyard: Failed & Rejected First-Order Acceleration Designs

All quantitative thresholds below are deterministically verified by `sim.py` on ill-conditioned quadratics (`kappa = 10^2, 10^3, 10^4`) and L2-regularized logistic regression.

---

## 1. Naive Fixed Heavy-Ball Momentum Without Lookahead (`beta = 0.9`)
- **Strategy**: Use Polyak Heavy-Ball (`x_{k+1} = x_k - (1/L) grad f(x_k) + 0.9 * (x_k - x_{k-1})`) with a fixed scalar momentum and no Nesterov lookahead evaluation at `y_k`.
- **Breaks at**: High condition numbers (`kappa >= 10^3`) and non-quadratic objectives (L2-logistic regression). Fixed `beta = 0.9` stalls at `O(kappa)` linear scaling once `sqrt(kappa) > 1 / (1 - beta)`:
  - `kappa = 10^4` quadratic: **`9,018` iterations** vs **`1,368` iterations** for `Nesterov-AGM+Restart` (**`6.59×` slower**).
  - L2-logistic regression: **`163` iterations** with **`41` non-monotone overshoot ripples** vs **`102` iterations** (`0` ripples) for `Nesterov-AGM+Restart`.
- **Salvage**: Evaluate the gradient at the Nesterov lookahead point `y_k = x_k + beta_k (x_k - x_{k-1})` and pair with adaptive gradient restart.

## 2. Unrestarted Smooth Nesterov AGM on Strongly Convex / Ill-Conditioned Problems
- **Strategy**: Run the smooth `O(1/k^2)` Nesterov sequence `t_{k+1} = (1 + sqrt(1 + 4 t_k^2))/2` continuously without restart when the objective is locally strongly convex (`mu > 0`).
- **Breaks at**: Over-damped -> under-damped momentum transition once `beta_k -> 1` exceeds the optimal strongly-convex momentum `(sqrt(kappa) - 1) / (sqrt(kappa) + 1)`. The iterate overshoots the valley and oscillates in large non-monotone ripples:
  - `kappa = 100`: `560` iters (`100` ripples) vs `132` iters (`0` ripples) with restart (**`4.24×` slower**).
  - `kappa = 1,000`: `3,304` iters (`1,421` ripples) vs `464` iters (`0` ripples) with restart (**`7.12×` slower**).
  - `kappa = 10,000`: hits `15,000` cap (`6,573` ripples) vs `1,368` iters (`0` ripples) with restart (**`>10.96×` slower**).
- **Salvage**: Apply O'Donoghue-Candes adaptive gradient restart (`<grad f(y_k), x_{k+1} - x_k> > 0 -> reset t = 1`), automatically recovering the optimal `O(sqrt(kappa) log(1/eps))` linear rate without knowing `mu`, with **`0` non-monotone ripples**.

## 3. Over-Aggressive Step Size (`eta > 1/L` for Nesterov AGM, `eta > 2/L` for GD)
- **Strategy**: Push learning rate `eta` past the smoothness stability ceiling (`eta = 1.5 / L` for Nesterov AGM or `eta = 2.05 / L` for GD) to chase faster initial descent.
- **Breaks at**: `eta > 1/L` on Nesterov AGM (momentum amplifies high-eigenvalue overshoot, blowing up past `1e12` in **`59` iterations** at `eta = 1.5/L`) and `eta > 2/L` on GD (Lean Theorem 12 `step_size_instability_amplifies`, diverging past `1e6` within `200` iterations at `eta = 2.05/L`).
- **Salvage**: Enforce `eta <= 1/L` (or backtracking line search for unknown `L`) to preserve the Lyapunov descent inequality (Lean Theorem 8 `lyapunov_potential_descent_step`).
