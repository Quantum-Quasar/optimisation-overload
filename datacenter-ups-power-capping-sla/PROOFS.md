# Mathematical Derivations & Formal Proofs (`datacenter-ups-power-capping-sla`)

## 1. Phase-Asymmetric DVFS Elasticity & KKT Power Allocation
Each GPU follows the superlinear DVFS power law $P(f) = P_{\text{idle}} + P_{\text{dyn}} f^{\gamma}$ ($\gamma = 2.5$, $P_{\text{idle}} = 140\text{ W}$, $P_{\text{dyn}} = 560\text{ W}$).
- **Prefill GPUs (compute-bound):** $\text{Throughput}_{\text{pf}}(f) \propto f$, so marginal throughput-per-watt is positive up to $f = 1.0$.
- **Decode GPUs (HBM-bandwidth-bound):** Above the memory-wall knee $f_{\text{knee}} = 0.68$, $\frac{\partial \text{Throughput}_{\text{dec}}}{\partial f} = 0$, while $\frac{\partial P}{\partial f} = \gamma P_{\text{dyn}} f^{\gamma - 1} > 0$.

Therefore, any uniform rack cap $f_{\text{pf}} = f_{\text{dec}} > f_{\text{knee}}$ is **strictly Pareto-dominated**: clamping decode GPUs to $f_{\text{knee}}$ frees $P(f) - P(f_{\text{knee}})$ watts per decode GPU with zero TPOT degradation and transfers those watts to compute-bound prefill GPUs, strictly increasing total rack throughput at identical rack power.

## 2. UPS Transient Peak-Shaving Energy Balance
With rack-local UPS energy $E_t$ (kJ), safety floor $E_{\min} = 0.15 E_{\text{cap}}$, discharge $P_{\text{dis},t}$, and recharge $P_{\text{chg},t}$:
$$E_{t+1} = E_t + \eta P_{\text{chg},t} \Delta t - P_{\text{dis},t} \Delta t \ge E_{\min}, \quad P_{\text{grid},t} = P_{\text{gpu},t} - P_{\text{dis},t} + P_{\text{chg},t} \le P_{\text{cap},t}.$$
Bounded discharge during brief prefill surges expands transient rack GPU power to $P_{\text{cap},t} + P_{\text{dis},t}$ with zero PDU trips and recharges during demand valleys.

## 3. Lean 4.36.0 Machine-Checked Theorems (`proofs.lean`)
Verified via `/usr/bin/lean datacenter-ups-power-capping-sla/proofs.lean` (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom `axiom`):
1. `rack_cap_prevents_breaker_trip` — $P_{\text{pf}} + P_{\text{dec}} \le P_{\text{cap}} \implies$ safe rack power.
2. `power_reallocation_conserves_rack_budget` — Shifting $\Delta$ watts from decode to prefill conserves total power.
3. `phase_aware_pareto_dominates_uniform` — Strictly higher prefill throughput at equal decode throughput and rack power.
4. `higher_throughput_lower_power_improves_tpw` — Cross-multiplied exact throughput-per-watt improvement.
5. `uncapped_rack_trips_pdu_breaker` — Witness: $128 \times 700 = 89{,}600\text{ W} > 72{,}000\text{ W}$.
6. `ups_energy_floor_preserved` — Bounded discharge preserves $E_{t+1} \ge E_{\min}$.
7. `ups_shaving_expands_transient_budget` — Positive UPS discharge strictly expands transient rack budget.
8. `dvfs_30pct_freq_cut_saves_657_per_mille` — 30% frequency cut saves 65.7% of cubic dynamic power.
9. `sla_freq_bound_transitive` — Transitivity of SLA frequency floor.
10. `two_step_zero_trips` — Zero breaker trips compose additively.
