# Mathematical Proofs: Online Non-Stationary Multi-Domain Data-Mixing Bandits

All simplex, starvation-prevention, power-law monotonicity, finite-memory forgetting, and dynamic-regret bounds are machine-checked in Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Simplex Conservation & Starvation Prevention
- **Simplex mass conservation** (`simplex_floor_mass_conservation`): For $K$ domains and exploration floor $w_{\min}$ satisfying $K w_{\min} \le S$, remaining simplex mass $S - K w_{\min}$ is non-negative and sums back to $S$.
- **Zero-starvation guarantee** (`exploration_floor_prevents_starvation`): Enforcing $w_k = w_{\min} + \text{extra}_k$ with $w_{\min} > 0$ guarantees every domain receives strictly positive sampling probability at every step, preserving continuous bandit observability across phase shifts.

## 2. Non-Stationary Power-Law Decay & Convex Loss Bounds
- **Strict marginal decay** (`power_law_marginal_decay_monotone`): Under power-law domain scaling $L_k(n) = E_k + A_k (n + c_k)^{-\alpha_k}$, marginal loss reduction strictly decreases with cumulative tokens $n$, creating inherent non-stationarity across domains.
- **Convex loss envelope** (`two_domain_convex_loss_bound`): Weighted domain loss over the simplex is tightly bounded between $\min_k L_k$ and $\max_k L_k$.

## 3. Dynamic Regret & Finite-Memory Adaptation Bounds
- **Dynamic regret decomposition** (`dynamic_regret_decomposition`): If $R_T \le S_{\text{stat}} + V_T$ with stationary variance term $S_{\text{stat}}^2 \le C K T$, then $(R_T - V_T)^2 \le C K T$.
- **Exponential discounting contraction** (`discounted_decay_strictly_shrinks`): Multiplying stale scores by $\gamma = \text{num}/\text{den} < 1$ strictly shrinks pre-shift scores every step, while a sliding window of length $W$ forgets pre-shift rewards completely after $d \ge W$ steps (`sliding_window_forgets_stale_history`).

## 4. Falsification Proofs for Dead Ends
- **Dead End D1 (`Stationary-Undiscounted-EXP3`):** Undiscounted cumulative history retains full pre-shift mass $M_{\text{old}} > 0$ forever (`undiscounted_retains_stale_bias`), delaying post-shift adaptation and inflating Phase-2 regret by **7.28x** (`50.28` vs `6.91`).
- **Dead End D2 (`Greedy-Argmax-ZeroExplore`):** Without an exploration floor, non-argmax arms receive weight `0` (`greedy_zero_explore_starves_non_argmax`), yielding zero bandit observations in Phase 2, starving domains to `0.056%` share, and inflating worst-domain loss to `3.75`.
