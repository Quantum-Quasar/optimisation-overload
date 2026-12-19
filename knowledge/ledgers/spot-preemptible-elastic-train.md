# Ledger: Preemptible Spot GPU Elastic LLM Training under Correlated Preemption Storms
- **Directory:** `spot-preemptible-elastic-train/`
- **Audit Section(s):** `Wave 21 / Sec 6.3`
- **Verification Contract:** `python3 spot-preemptible-elastic-train/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`AnchorSpot-Elastic` (12.5% On-Demand Anchor Pool + Elastic Spot Pool + Batch/LR Rescaling + 30s Grace P2P Flush)** | `[PROMISING]` | Cuts cost per good step **60.0%** vs 100% On-Demand (`$2.75` vs `$6.87/step`, `0.40x OD`) at `91.2%` effective goodput, **`0` P2P state wipes** (`min_alive = 8` anchors during 100% Spot storm), `74` clean 30s grace-period P2P flushes (`0` rollbacks), and exact convergence parity (`val_loss = 2.0808`, `delta = -9.7e-12`). | Exact P2P state survival (`0` wipes) & convergence parity (`|delta| < 1e-10`) | Requires `>= 1` (recommended `10%–15%`) On-Demand anchors and RDMA/IB P2P flush `< 30s` grace period (`7.5s <= 30s`). |
| **100% On-Demand Baseline (`64` OD Nodes)** | `[MIXED]` | `99.3%` goodput, `0` wipes, `0` rollbacks, reference `val_loss = 2.0808`, but costs `$6.87/good-step` (`2.50x` more expensive than `AnchorSpot-Elastic`). | Exact reference baseline | Prohibitive cloud GPU cost when `60%–75%` Spot discounts are available. |
| **Pure Spot Rigid Gang-Scheduling (`N=64` All-or-Nothing)** | `[NOT PROMISING]` | Breaks at per-node hazard `lambda* = 0.0525/node-hr` (`1.27x OD`, `23.0%` goodput); on 24h correlated storm trace, collapses to `24.8%` goodput with `23` rollbacks and costs `$7.61/step` (`1.11x OD` — cost inversion!). | Exact per-step convergence, catastrophic availability collapse | Rigid gang survival `p^N` collapses exponentially past `lambda* = 0.0525/node-hr` at `N=64`. |
| **Zero-Anchor Pure Spot P2P Checkpointing (`A=0`)** | `[NOT PROMISING]` | A 100% regional Spot reclaim storm wipes 100% of in-DRAM P2P replicas (`p2p_state_wipes = 1`, `min_alive = 0`), forcing `180s` cold S3 reload + uncommitted-step rollback; `A >= 1` anchors cuts wipes to `0`. | **Inexact / Lossy state** (100% P2P replica wipe on regional reclaim) | Breaks immediately at `A = 0` under correlated regional Spot storms (`f_storm = 1.0`). |
| **Naive Elastic Shrinking Without LR/Batch Rescaling** | `[NOT PROMISING]` | Shrinking active workers below `rho <= 0.5625` (`<= 36/64` nodes) with fixed peak LR triggers an Edge-of-Stability loss cliff (`delta = +1.008` at `rho = 0.5625`, `+2.918` at `rho = 0.25` vs `+0.0000` rescaled); degrades 24h final `val_loss` by `+0.4950` (`2.5758` vs `2.0808`). | **Inexact** (severe convergence degradation `+0.4950` val loss) | Breaks at `N_alive / N_0 <= 0.5625` without gradient-accumulation conservation + sqrt LR rescaling. |

## Reusable Verified Primitives (For Other Problems)
- **`OnDemandAnchorP2PPool` (`spot-preemptible-elastic-train/training_policies.py`, `proofs.lean:correlated_storm_anchor_p2p_survival`)**: Reserves a small `10%–15%` On-Demand anchor pool (`A >= 1`) holding live in-DRAM P2P checkpoint replicas, proving `A + (S - k) >= 1` (`0` state wipes) even under 100% regional Spot eviction storms.
- **`GracePeriodAsyncP2PFlush` (`spot-preemptible-elastic-train/training_policies.py`, `proofs.lean:grace_period_async_flush_feasible`)**: Streams in-flight optimizer/gradient state over RDMA/IB to anchors inside the cloud 30s preemption grace window (`7.5s <= 30s`), eliminating rollback waste (`0` rollbacks vs `23` for cold S3).
- **`ElasticBatchLRConserver` (`spot-preemptible-elastic-train/training_policies.py`, `proofs.lean:elastic_effective_batch_conservation`, `proofs.lean:unscaled_lr_stability_restoration`)**: Dynamically adjusts gradient accumulation (`N_alive * m * G_new = N_0 * m * G_0`) and applies exact $\sqrt{B_{\text{eff}}/B_0}$ LR rescaling below the accumulation cap, preserving `< 0.005` validation-loss parity down to `12.5%` surviving workers.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Pure Spot training with rigid gang-scheduling (`N=64` all-or-nothing) using Young-Daly S3 checkpointing (`48s` dump) without elastic shrinking or On-Demand anchors.
  - **`breaks_at`:** Per-node preemption hazard `lambda >= lambda* = 0.0525/node-hr` (at `N=64` with 15-min replacement), where effective cost-per-good-step inverts to `1.27x` On-Demand (`23.0%` goodput). On the 24h correlated storm trace (`lambda = 0.055/node-hr`), goodput collapses to `24.8%` with `23` rollbacks and cost hits `$7.61/step` (`1.11x` On-Demand).
  - **`salvage`:** Young-Daly optimal checkpoint intervals remain valid for sizing S3 fallback frequency, and per-step convergence is unaffected whenever the full 64-node gang is alive.
  - **`closeness`:** Viable only for tiny clusters (`N <= 8`) or ultra-low preemption hazard (`lambda < 0.015/node-hr`) with fast `< 2 min` Spot replacement, or when replaced by elastic gang scaling (`AnchorSpot-Elastic`).
- **`kind`:** `known_barrier`
  - **`strategy`:** Pure Spot elastic training with `A = 0` On-Demand anchor nodes relying solely on peer-to-peer Spot-to-Spot in-DRAM checkpoint replication.
  - **`breaks_at`:** `A = 0` under any correlated regional Spot reclaim storm (`f_storm = 1.0`, evicting all `S` Spot nodes simultaneously), where surviving P2P replicas drop to `0 + (S - S) = 0` (`p2p_state_wipes = 1`), forcing `180s` cold S3 reload and uncommitted-step rollback.
  - **`salvage`:** In-DRAM P2P checkpointing (`7.5s` flush) is `6.4x` faster than S3 (`48s`) and fits inside the 30s grace window once at least `A >= 1` On-Demand anchor node hosts a replica (`0` wipes proved in Lean 4 Theorem 2).
  - **`closeness`:** Survives without On-Demand anchors only if Spot nodes are spread across uncorrelated multi-region/multi-cloud failure domains (which introduces prohibitive WAN all-reduce latency unless paired with DiLoCo).
- **`kind`:** `false_step`
  - **`strategy`:** Elastic Spot worker shrinking without compensating gradient accumulation or LR rescaling (keeping fixed 64-node peak LR `eta_0` as active workers drop during storms).
  - **`breaks_at`:** Active worker fraction `rho = N_alive / N_0 <= 0.5625` (`<= 36/64` nodes), where mini-batch curvature inflation crosses the Edge-of-Stability limit (`val_loss delta = +1.008`, escalating to `+2.918` at `rho = 0.25`), causing `+0.4950` permanent validation-loss degradation on the 24h trace (`2.5758` vs `2.0808`).
  - **`salvage`:** Elastic worker shrinking achieves `85%–91%` goodput and `60%` cost savings once paired with `ElasticBatchLRConserver` (exact gradient-accumulation batch conservation + $\sqrt{B_{\text{eff}}/B_0}$ LR rescaling, reducing loss delta to `< 1e-10`).
  - **`closeness`:** Tolerable only for tiny elastic fluctuations (`rho > 0.70`, `< 30%` node loss) or models trained far below the Edge-of-Stability peak LR.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `AnchorSpot-Elastic` with `byzantine-geo-wan-diloco` (`DiLoCo` outer-loop local SGD) to allow Spot worker pools to span multiple cloud regions without regional storm correlation while keeping On-Demand anchors minimal (`< 5%`).
- [ ] Integrate `async-checkpoint-recovery` double-buffered CPU pinning on anchor nodes to shrink `p2p_flush_time_s` below `3.0s` for `405B+` parameter models.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 6.3:** `[Empirical Note — Promising]` `AnchorSpot-Elastic` (`12.5%` On-Demand anchors + `87.5%` elastic Spot workers + exact batch/LR rescaling + `7.5s` 30s-grace async P2P flush) cuts 64-node H100 LLM training cost per good step by **60.0%** (`$2.75` vs `$6.87/step`, `0.40x` On-Demand) at `91.2%` goodput, `0` P2P state wipes, `0` rollbacks, and exact convergence parity (`|delta| < 1e-10`; 9 Lean 4 `Init` theorems verified).
- **Section 6.3:** `[Empirical Note — Not Promising / Falsified]` Rigid 64-node Spot gang-scheduling (`breaks_at lambda* = 0.0525/node-hr`, `1.11x–1.27x` On-Demand cost inversion), zero-anchor Spot P2P checkpointing (`breaks_at A = 0` under 100% regional storms), and unscaled-LR elastic shrinking (`breaks_at rho <= 0.5625`, `+0.4950` to `+2.918` val-loss cliff) all fail.
