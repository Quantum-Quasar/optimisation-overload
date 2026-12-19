# `async-rl-offpolicy-staleness-bound` (`StaleGuard-AsyncRL`)

**Wave 26 Research Lab** — Bounded-staleness asynchronous actor-learner RL (`StaleGuard-AsyncRL`) combining a hard rollout lag gate (`tau <= tau_max`), V-trace truncated importance sampling (`rho_bar = min(rho, c_bar)`), and AM-GM optimal weight-sync cadence `K*` across `64–512` GPUs.

## Technical Overview
1. **Hard Staleness Gate (`tau <= tau_max = 4`):** Bounds cumulative TV drift (`<= tau_max * delta`) and quadratic KL drift (`<= tau_max^2 * eps = 0.0352 <= 0.05`), rejecting extreme straggler trajectories before they corrupt learner gradients.
2. **V-Trace Truncated IS (`rho_bar = min(rho, c_bar = 1.5)`):** Enforces a deterministic lag-independent variance ceiling `Var(rho_bar) <= c_bar^2 = 2.25`, eliminating the `exp(2·T·KL)` variance explosion of unclipped sequence-level IS.
3. **Closed-Form Optimal Weight-Sync Cadence `K*`:** Minimizes `J(K) = T_sync(G)/K + lambda * K` via `K* = clamp(round(sqrt(T_sync(G) / lambda)), 1, tau_max - tau_pipe + 1)`, eliminating actor/learner idle bubbles and straggler waits while staying inside the KL safety budget.

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`)
**9 theorems** in pure Lean 4 core (`Init` only — zero `import Mathlib`, zero `sorry`, zero custom axioms):
1. `cumulative_lag_tv_drift_bound` — Exact induction proof `cumDrift delta tau = tau * delta`.
2. `staleness_cap_kl_monotonicity` — Quadratic KL bound under `tau <= tau_max` and strict breach for `tau_unb > tau_max`.
3. `truncated_is_variance_ceiling` — Deterministic ceiling `min rho c_bar <= c_bar` and `(min rho c_bar)^2 <= c_bar^2`.
4. `unclipped_is_exceeds_ceiling` — Any `rho > c_bar` strictly exceeds `c_bar^2`.
5. `sync_bubble_elimination_strict_dominance` — Exact bubble & straggler savings of async overlap over sync RL.
6. `sync_straggler_bubble_amplification` — Proves `(s - 1) * t_avg > 0` wasted cycles under `s >= 2` tail stragglers.
7. `cadence_am_gm_optimality` — Exact integer AM-GM global optimality `2 * k * (k_star * lam) <= t_sync + lam * k^2`.
8. `cadence_too_frequent_strictly_suboptimal` — Proves `K = 1` strictly loses to `K* >= 2`.
9. `staleness_gate_preserves_kl_budget` — Proves `tau_pipe + (k - 1) <= tau_max` preserves quadratic KL safety for all accepted samples.

## Verified Metrics (`sim.py` / `verify.py`, `64..512` GPUs)
| GPUs | `K*` | Sync (`ms`) | `StaleGuard` (`ms`) | Speedup | Sync Util | `SG` Util | `SG` Max KL | `SG` IS Var | `SG` Reward | Unb Async KL / Rew | Unclipped IS Var / Rew |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64` | `1` | `1355.0` | **`462.7`** | **`2.93×`** | `28.8%` | **`84.3%`** | `0.0274` | `0.014` | **`0.980`** | `1.168` / `0.000` | `5.6` / `0.550` |
| `128` | `2` | `1475.4` | **`456.4`** | **`3.23×`** | `26.4%` | **`85.5%`** | `0.0352` | `0.022` | **`0.979`** | `1.429` / `0.000` | `12.3` / `-0.124` |
| `256` | `2` | `1595.8` | **`464.1`** | **`3.44×`** | `24.4%` | **`84.0%`** | `0.0352` | `0.021` | **`0.979`** | `1.326` / `0.000` | `37.2` / `-0.500` |
| `512` | `2` | `1716.2` | **`471.8`** | **`3.64×`** | `22.7%` | **`82.7%`** | `0.0352` | `0.022` | **`0.979`** | `2.272` / `0.000` | `17.1` / `0.733` |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
python3 sim.py
```
