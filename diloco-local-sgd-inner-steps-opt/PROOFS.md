# Mathematical Proofs: `diloco-local-sgd-inner-steps-opt`

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Closed-Form Optimal Inner-Step Horizon $H^*$
Let $t_{\text{step}}$ be the local inner-step compute time, $C_{\text{wan}}$ the WAN Ring-AllReduce time, and $\lambda_{\text{drift}} H^2$ the quadratic cross-island client-drift penalty per outer round. The effective wall-clock cost per unit of optimization progress scales as
$$J(H) \propto \left(1 + \lambda_{\text{drift}} H^2\right)\left(t_{\text{step}} + \frac{C_{\text{wan}}}{H}\right) \approx t_{\text{step}} + \frac{C_{\text{wan}}}{H} + \lambda_{\text{drift}} t_{\text{step}} H.$$
By AM-GM (`am_gm_squared_gap`), the continuous minimizer satisfies
$$H^* = \sqrt{\frac{C_{\text{wan}}}{\lambda_{\text{drift}} \, t_{\text{step}}}}.$$

## 2. Regime Failure Bounds
- **Synchronous WAN ($H=1$)**: Pays $C_{\text{wan}}$ every step (`diloco_cuts_wan_syncs_by_h`, `sync_h1_wan_comm_dominates_96pct`), spending $>90\%$ of wall-clock time on WAN stalls vs $<10\%$ at $H^*$ (`hstar_cuts_wan_overhead_below_10pct`).
- **Excessive $H$**: Quadratic drift scales as $H^2$ (`quadratic_drift_strictly_monotone`); raising $H$ by $5\times$ ($500 \to 2500$) inflates drift penalty by $25\times$ (`excessive_h_25x_drift_penalty`).
- **Nesterov Outer Momentum**: Setting $\mu = 0.9$ yields a $10\times$ steady-state effective outer step amplification over $\mu = 0$ FedAvg (`nesterov_mu_09_effective_step_10x`) with exact pseudo-gradient conservation (`pseudo_grad_conservation_step`).
