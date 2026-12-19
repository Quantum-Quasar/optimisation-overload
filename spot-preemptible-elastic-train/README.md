# `spot-preemptible-elastic-train` (Wave 21)

Investigating LLM training on preemptible Spot GPU instances (`70%` discount vs On-Demand: `$9.60` vs `$32.00/node-hr` for 8xH100 nodes on a 64-node / 512-GPU cluster) under correlated regional preemption storms, combining optimal Young-Daly/Weibull checkpoint intervals, elastic gang-size scaling, and hybrid On-Demand anchor nodes for zero-loss P2P state survival.

## Problem & Failure Modes

Naive Spot training fails in three distinct regimes:
1. **Rigid Spot Gang-Scheduling Cost Inversion:** Requiring all `N=64` Spot nodes simultaneously causes exponential availability collapse (`p^64`). Past per-node preemption hazard **`lambda* = 0.0525/node-hr`**, rigid Spot costs **`1.27x`** On-Demand per good step (`23.0%` goodput); on our 24h correlated storm trace, it collapses to **`24.8%`** goodput with `23` rollbacks and costs **`$7.61/step` (`1.11x` On-Demand)** despite the 70% Spot discount.
2. **Zero-Anchor Correlated Regional Storm P2P Wipe:** With `A = 0` On-Demand anchors, a 100% regional Spot reclaim storm wipes all in-DRAM P2P checkpoint replicas (`p2p_state_wipes = 1`, `min_alive = 0`), forcing `180s` cold S3/GCS reload and uncommitted-step rollback.
3. **Unscaled LR Elastic Shrinking Loss Cliff:** Shrinking active workers without batch conservation or LR rescaling breaks Edge-of-Stability curvature bounds at **`rho = N_alive / N_0 <= 0.5625`** (`<= 36/64` nodes, `val_loss delta = +1.008`, spiking to `+2.918` at `rho = 0.25`), permanently degrading 24h validation loss by **`+0.4950`** (`2.5758` vs `2.0808` On-Demand).

## Novel Method: `AnchorSpot-Elastic`

`AnchorSpot-Elastic` combines three primitives:
1. **12.5% On-Demand Anchor Pool (`8` OD + `56` Spot):** Holds live in-DRAM P2P checkpoint replicas across the `8` non-preemptible anchors, guaranteeing `>= 8` surviving replicas (`0` P2P state wipes) even during a 100% regional Spot eviction storm.
2. **30s Grace-Period Async P2P Flush + Weibull Checkpointing:** Flushes in-flight gradients & optimizer state to the anchor pool in `7.5s <= 30s` grace window (`74` clean flushes, `0` rollbacks) vs `48s > 30s` cold S3 dumps.
3. **Elastic Batch Conservation + Exact Linear/Sqrt LR Rescaling:** Dynamically scales gradient accumulation (up to `4x`, preserving exact global batch for `rho >= 0.25`) and applies exact $\sqrt{B_{\text{eff}}/B_0}$ LR rescaling below `rho = 0.25`, maintaining exact convergence parity (`|val_loss_delta| < 1e-10`).

## Headline 24-Hour Results (`64x 8H100`, Seed 42)

| Policy | Pool (OD + Spot) | $/Good Step | Cost vs OD | Effective Goodput | P2P Wipes | Grace Flushes | Rollbacks | Final Val Loss ($\Delta$ vs OD) | Min Alive |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **100% On-Demand Baseline** | 64 + 0 | $6.87 | 1.00x | 99.3% | 0 | 0 | 0 | 2.0808 (+0.0000) | 64 |
| **Pure Spot Rigid Gang** | 0 + 64 | $7.61 | **1.11x** | **24.8%** | 1 | 0 | 23 | 2.0808 (+0.0000) | 0 |
| **Naive Elastic Pure Spot** | 0 + 64 | $2.22 | 0.32x | 85.0% | **1** | 0 | 1 | **2.5758 (+0.4950)** | 0 |
| **`AnchorSpot-Elastic` (Novel)** | **8 + 56** | **$2.75** | **0.40x (-60.0%)** | **91.2%** | **0** | **74** | **0** | **2.0808 (-0.0000)** | **8** |

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

9 pure Lean 4 `Init` theorems (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom axioms):
1. `spot_vs_ondemand_cost_crossover`: Exact Spot vs On-Demand cost-per-good-step crossover and inversion.
2. `correlated_storm_anchor_p2p_survival`: Surviving P2P hosts `A + (S - k) >= 1` for `A >= 1`, vs `0` wipe when `A = 0, k = S`.
3. `elastic_effective_batch_conservation`: Exact global batch conservation `N_alive * m * G_new = N_0 * m * G_0`.
4. `nat_pow_lt_pow_of_lt` & `rigid_gang_availability_collapse`: Exponential availability decay `p^N < D^N` and strict decay with `N`.
5. `hybrid_cluster_hourly_cost_saving`: Exact hourly cost conservation and strict savings for `S >= 1, c_spot < c_od`.
6. `grace_period_async_flush_feasible`: 30s grace-period flush margin (`t_flush <= t_grace`) vs interrupted cold dump.
7. `young_daly_p2p_overhead_dominance`: Strict checkpoint overhead dominance of P2P flush over S3.
8. `unscaled_lr_stability_restoration`: Stability violation under unscaled LR shrinking vs exact LR rescaling restoration.

## Reproduction Commands

```bash
$HOME/.elan/bin/lean spot-preemptible-elastic-train/proofs.lean
python3 spot-preemptible-elastic-train/verify.py
python3 -m pytest spot-preemptible-elastic-train/
```
