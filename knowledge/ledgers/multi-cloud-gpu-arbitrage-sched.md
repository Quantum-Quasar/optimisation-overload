# Ledger: Cross-Cloud Spot/Reserved GPU Arbitrage & Egress-Aware Placement MDP
- **Directory:** `multi-cloud-gpu-arbitrage-sched/`
- **Audit Section(s):** Wave 42 — Multi-Cloud GPU Spot/Reserved Arbitrage & Egress-Aware Scheduling
- **Verification Contract:** `python3 multi-cloud-gpu-arbitrage-sched/verify.py` (`PASS`)
- **Last Updated:** Wave 42 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `EgressAware-Hysteresis-MDP`** | `[PROMISING]` | **\$0.11373/1M tok** (Bellman optimal, `0` migrations) and **\$0.12214/1M tok** (online hysteresis, `10` migrations), saving **42.03%** vs F1 | Exact Bellman DP | Switching hysteresis $(c_i - c_j) H > C_{\mathrm{mig}}$ eliminates egress thrashing while capturing persistent multi-cloud spot spreads |
| **Algo 2: `ReservedBase-SpotBurst-Portfolio`** | `[PROMISING]` | Optimal reserved base $R^* = 12$ GPUs + stateless multi-cloud spot burst achieves **\$0.17067/1M tok**, saving **53.66%** vs F2 and **19.00%** vs F1 | Exact convex Newsvendor | Pins stateful KV/checkpoints to zero-egress reserved home cloud while offloading stateless burst to cheapest multi-cloud spot |
| **F1: `Greedy-CheapestSpot-Chasing`** | `[NOT PROMISING]` | **66 weekly migrations**, burning **51.12%** of total bill on egress + cold-start downtime (**\$0.21069/1M tok**) | Exact trace | Zero-hysteresis chasing ignores \$4.05/GPU egress fee on 45 GB stateful migrations |
| **F2: `Static-SingleCloud-ReservedPeak`** | `[NOT PROMISING]` | **40.04% idle reserved GPU-hours**, costing **\$0.36831/1M tok** (`3.24x` Bellman optimal) | Exact trace | Peak-provisioning for 3.5:1 diurnal traffic wastes reserved spend during overnight troughs |

## Reusable Verified Primitives (For Other Problems)
- **`EgressHysteresisBellmanDP`**: Finite-horizon backward Bellman placement solver with preemption-adjusted spot pricing and asymmetric cross-cloud egress costs. Lives in `multi-cloud-gpu-arbitrage-sched/simulator.py` (`solve_bellman_egress_mdp`) and `proofs.lean` (`hysteresis_migration_optimality_condition`, `bellman_step_dominates_stay_and_migrate`).
- **`NewsvendorStatelessBurstPortfolio`**: Exact convex reserved-base sizing with spot-pool capacity cap and zero-state-egress stateless offload. Lives in `simulator.py` (`simulate_reserved_base_spot_burst`) and `proofs.lean` (`hybrid_reserved_spot_beats_ondemand`, `stateless_offload_eliminates_state_egress`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F1 — Instantaneous zero-hysteresis cheapest-spot chasing across AWS, GCP, and NeoCloud for stateful GPU serving/training nodes.
  - **`breaks_at`:** Any stateful workload where $B_{\mathrm{state}} \cdot c_{\mathrm{egress}} > (c_i - c_j) \cdot H_{\mathrm{stay}}$ (`zero_hysteresis_thrashing_loss`); at 45 GB state and \$0.09/GB egress, 66 weekly switches burn `51.12%` of total spend on migration overhead.
  - **`salvage`:** Multi-cloud spot price monitoring remains valuable once gated by the exact hysteresis band (Algo 1) or restricted to stateless $B_{\mathrm{state}} = 0$ burst jobs (Algo 2).
  - **`closeness`:** Only profitable for purely stateless, zero-egress batch inference jobs ($B_{\mathrm{state}} < 1$ GB).
- **`kind`:** `regime_inversion`
  - **`strategy`:** F2 — Provisioning 100% of peak diurnal demand ($D_{\max}=64$ GPUs) on 1-year reserved instances in a single cloud.
  - **`breaks_at`:** Diurnal peak-to-trough ratio $\ge 2.0$: burns `40.04%` idle GPU-hours (`newsvendor_peak_reserved_idle_waste`) and costs `\$0.36831/1M tok` (`2.16x` Algo 2).
  - **`salvage`:** Reserved capacity is optimal for the flat base floor $R^* = 12$ GPUs (Algo 2) where utilization stays near 100%.
  - **`closeness`:** Only competitive for flat 24/7 steady-state batch training workloads with utilization $> 95\%$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `EgressAware-Hysteresis-MDP` to stochastic spot-price regime switching (Markov-modulated jump processes) with carbon-intensity weighting.
- [ ] Compose with `disaggregated-pd-routing/` to split stateless prefill across spot clouds while pinning KV-heavy decode to reserved home regions.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 42 (Multi-Cloud GPU Arbitrage):** `[Empirical Note — Promising]` `EgressAware-Hysteresis-MDP` (`\$0.11373/1M tok` Bellman optimal; `\$0.12214/1M tok` online, `-42.03%` vs greedy) and `ReservedBase-SpotBurst-Portfolio` ($R^*=12$, `\$0.17067/1M tok`, `-53.66%` vs peak reserved) minimize total multi-cloud token cost across AWS/GCP/NeoCloud, falsifying zero-hysteresis spot chasing (`66` migrations/wk, `51.12%` egress waste) and peak-provisioned single-cloud reserved fleets (`40.04%` idle waste) (`multi-cloud-gpu-arbitrage-sched/`, 10 Lean 4.36.0 theorems).
