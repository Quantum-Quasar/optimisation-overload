# Ledger: Optimal DiLoCo Inner-Step Horizon H* & Nesterov Outer-Momentum Tuning
- **Directory:** `diloco-local-sgd-inner-steps-opt/`
- **Audit Section(s):** `Wave 67 — Optimal DiLoCo Inner-Step Horizon H* & Nesterov Outer-Momentum Tuning`
- **Verification Contract:** `python3 diloco-local-sgd-inner-steps-opt/verify.py` (`PASS`), `/usr/bin/lean diloco-local-sgd-inner-steps-opt/proofs.lean` (`PASS`), `pytest -q diloco-local-sgd-inner-steps-opt/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 67 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ClosedForm-HStar-WAN-Opt`** | `[PROMISING]` | Analytical $H^* = \operatorname{round}(\sqrt{C_{\text{wan}} / (\lambda_{\text{drift}} t_{\text{step}})})$ balances WAN sync vs quadratic drift with `< 1e-13` pseudo-gradient parity. | Exact (`< 1e-13` FP64) | Requires calibrated drift coefficient $\lambda_{\text{drift}}$ for target model/data heterogeneity |
| **`Adaptive-Nesterov-Outer-Momentum`** | `[PROMISING]` | Beats `Sync-DDP-H1` (D1) by `>= 5.0x`, `Excessive-H` (D2) by `>= 2.0x`, and `FedAvg mu=0` (D3) by `>= 1.5x` in wall-clock time-to-target. | Exact (`< 1e-13` FP64) | Outer momentum $\mu \approx 0.9$ requires outer LR $\eta_{\text{out}} \le 0.8$ to avoid overshoot |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving AM-GM $H^*$ optimality, quadratic drift monotonicity, and Nesterov $10\times$ step amplification. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Sync-DDP-H1-WAN`** | `[NOT PROMISING]` | Spends `> 90%` of wall-clock time in WAN AllReduce (`>= 5.0x` slower than $H^*$ + Nesterov). | Exact baseline | WAN bandwidth wall (`1–10 Gbps`) makes per-step sync untenable |
| **Dead End D2: `Excessive-H-Drift-Collapse`** | `[NOT PROMISING]` | Blindly setting $H = 2500$ inflates quadratic drift by `25x` vs $H=500$ (`>= 2.0x` slower convergence). | Exact | Non-quadratic cross-island drift destroys outer-averaging progress |
| **Dead End D3: `Zero-Outer-Momentum-FedAvg`** | `[NOT PROMISING]` | Plain FedAvg ($\mu = 0$) at $H^*$ converges `>= 1.5x` slower on ill-conditioned curvature ($\kappa = 50$). | Exact | Loses $1/(1-\mu)$ outer-step acceleration across slow eigenmodes |

## Reusable Verified Primitives (For Other Problems)
- **`compute_optimal_h_star` & `eval_adaptive_nesterov_outer`** (`diloco-local-sgd-inner-steps-opt/simulator.py`): Closed-form WAN inner-step horizon solver and multi-island Nesterov outer-SGD simulator.
- **Lean 4.36.0 DiLoCo Theorems (`diloco-local-sgd-inner-steps-opt/proofs.lean`)**: 10 zero-dependency theorems (`am_gm_squared_gap`, `quadratic_drift_strictly_monotone`, `nesterov_mu_09_effective_step_10x`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Run synchronous DDP ($H = 1$) AllReduce across geo-distributed islands over 1–10 Gbps WAN.
  - **`breaks_at`:** WAN sync latency ($20–40\text{ s}$) exceeds local step compute ($0.18–0.75\text{ s}$) by $30–130\times$, pushing comm fraction $>90\%$ and slowing convergence by `>= 5.0x`.
  - **`salvage`:** Ring AllReduce topology remains optimal once amortized over $H^*$ inner steps.
  - **`closeness`:** Amortize WAN sync across $H^* = \operatorname{round}(\sqrt{C_{\text{wan}} / (\lambda_{\text{drift}} t_{\text{step}})})$ local steps.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Maximize WAN amortization by setting $H = 2500$ inner steps per sync.
  - **`breaks_at`:** Quadratic cross-island drift $\propto \lambda_{\text{drift}} H^2$ grows $25\times$ between $H=500$ and $H=2500$, degrading wall-clock time-to-target by `>= 2.0x`.
  - **`salvage`:** Low WAN utilization ($<1\%$) is achievable only up to the AM-GM crossover $H^*$.
  - **`closeness`:** Cap $H$ at $H^*$ and damp $H$ dynamically as loss approaches target.
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D3 — Use optimal $H^*$ with plain FedAvg outer averaging ($\mu = 0$).
  - **`breaks_at`:** Without Nesterov momentum, slow curvature modes ($\kappa = 50$) require `>= 1.5x` more outer rounds and wall-clock time.
  - **`salvage`:** Exact pseudo-gradient averaging (`< 1e-13` parity) is preserved.
  - **`closeness`:** Enable outer Nesterov momentum $\mu \in [0.85, 0.92]$ (`Adaptive-Nesterov-Outer-Momentum`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Adaptive-Nesterov-Outer-Momentum` with FP8/Top-K pseudo-gradient compression to shrink $C_{\text{wan}}$ by $4\times$ and halve $H^*$ (further lowering drift).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 67 (DiLoCo Optimal $H^*$ & Outer Nesterov):** `[Empirical Note — Promising]` `ClosedForm-HStar-WAN-Opt` and `Adaptive-Nesterov-Outer-Momentum` beat $H=1$ sync WAN (`>= 5.0x`), excessive $H=2500$ (`>= 2.0x`), and $\mu=0$ FedAvg (`>= 1.5x`) with `< 1e-13` pseudo-gradient parity and `10` Lean 4.36.0 proofs (`diloco-local-sgd-inner-steps-opt/`).
- **Wave 67:** `[Empirical Note — Not Promising / Falsified]` Synchronous WAN $H=1$ (`>90%` comm stall), excessive $H=2500$ drift collapse (`>= 2.0x` slower), and $\mu=0$ FedAvg (`>= 1.5x` slower) are falsified (`diloco-local-sgd-inner-steps-opt/`).
