# Ledger: Spot & Preemptible Cluster Optimization Under Correlated Eviction Waves
- **Directory:** `spot-preemptible-training-mdp/`
- **Audit Section(s):** `Section 4.12.2` (Wave 22 — 7-Loop Extension 5/7; extends `async-checkpoint-recovery/` Section 4.12)
- **Verification Contract:** `python3 spot-preemptible-training-mdp/verify.py` (`PASS` — 7/7 deterministic gates + `/usr/bin/lean spot-preemptible-training-mdp/proofs.lean` `0 sorry` + `8/8` pytest passing; `claim.json` verified)
- **Last Updated:** Loop 5/7 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **P1: `CorrelatedSpot-MDP-Elastic` (Bellman DP + Hawkes Filter + 30s-Notice Async Peer-Drain + Elastic Rebind)** | `[PROMISING]` | **`$1.148`/uGPU-hr (`3.05×` cheaper / `-67.3%` vs. Pure On-Demand `$3.508`)**, **`95.0%` goodput**, **`100%` SLA** (`126.4h` vs. `132h`), **`99.98%` 30s-notice drain success** (`14.20s < 30s`), **`2.9%` OD fallback**; beats Heuristic-Threshold (`$1.176`, `92.6%` GP); `2.25×–3.40×+` cheaper across `60%–75%` spot discounts. | Exact Bellman DP (`max_residual = 1.46e-11`) + Lean 4 proofs | Captures bursty Hawkes cascades & 40-min wave droughts via finite-horizon Bellman value function, draining dirty shards cross-AZ in `14.2s` before 30s SIGKILL and invoking surgical OD fallback only near the slack frontier. |
| **P2: `MultiAZ-CorrSpread` (Pareto Multi-AZ Portfolio & Cross-AZ Buddy-Ring Allocator)** | `[PROMISING]` | Selects Pareto-optimal **$M^* = 2$ AZs** (`1.90×` variance reduction, `1.74%` cross-AZ comm overhead, `60%` single-wave survival `> 50%` $N_{\min}$, `14.20s` fan-in $\le 1$ drain), beating both Single-AZ (`$1.247`, `20.1` SIGKILLs) and over-fragmented $M = 4$ (`$1.208`, `3.86%` comm); exact `3.48×` variance reduction at $M = 4$. | Exact closed-form variance (`< 1e-12` parity) + Lean 4 proofs | Eliminates single-AZ `80%` wave collapse and `3.92×` receiver NIC fan-in saturation without over-paying cross-AZ AllReduce bandwidth; collapses cleanly to $M^* = 1$ when $\lambda_{\text{wave}} = 0$. |
| **P3: Classical Young–Daly Poisson Checkpointing Under Correlated Hawkes Waves** | `[NOT PROMISING]` | Collapses goodput to **`62.6%`** (`1,748.1` node-hrs rollback, `58×` MDP), misses `132h` SLA **`100%`** (`191.8h` wall), and costs **`1.67×`** MDP (`$1.922`/uGPU-hr). | Approximate (Poisson assumption violated) | Ignores 30s preemption notices and Hawkes burst clustering ($\eta = 0.72$), under-checkpointing during wave storms while paying blocking PFS stalls during calm periods. |
| **P4: Static Fixed-World-Size Spot Training ($N_{\text{req}} = N$)** | `[NOT PROMISING]` | Loses **`64.0%` of progress** (**`36.0%` goodput**, `4,080.0` node-hrs rollback, `334.1h` wall $\implies$ **`0%` SLA**), costing **`2.39×`** MDP (`$2.740`/uGPU-hr); analytical survival `0.2745` vs. `1.0000` elastic at $N = 64, p = 0.98$. | Exact (state, until stall) | Fixed-rank survival decays exponentially as $p^N$; any 1-of-64 preemption stalls the entire cluster for reprovisioning (`8–40 min`) + `300s` cold NCCL restart. |
| **P5: Synchronous PFS Emergency Checkpointing on 30s Cloud Notice** | `[NOT PROMISING]` | Exceeds `30s` notice whenever $\ge 8$ nodes flush (`38.7s` @ 8, `84.8s` @ 16, `319.7s` @ 51 nodes), suffering **`47.4` SIGKILL-corrupted checkpoints/run**, `699.9` node-hrs rollback, **`0%` SLA** (`140.4h`), and `1.22×` cost (`$1.401`). | **Corrupted** (SIGKILL mid-write) | Shared PFS aggregate bandwidth (`50 GB/s`) + $\log_2$ metadata lock contention hits a hard physical wall against `160 GB/node` concurrent wave dumps within `30s`. |
| **P6: Single-AZ Spot Replica Placement ($M = 1$) Under 80% Correlated Waves** | `[NOT PROMISING]` | Collapses capacity to `20% < 50%` $N_{\min}$ and drives peer-drain fan-in to **`3.92×`** (`41.93s > 30s`), causing **`20.1` SIGKILL-corrupted wave drains/run**, `251.6` node-hrs rollback (`8.4×` MDP), **`2.17×` higher OD burn** (`6.3%` vs. `2.9%`), `3.48×` higher variance vs. 4-AZ, and `83.3%` SLA at `127h`. | **Corrupted** (fan-in SIGKILL) | Concentrating 100% of spot replicas in one AZ removes cross-AZ drain targets and triggers mandatory OD spikes on every regional wave. |

## Reusable Verified Primitives (For Other Problems)
- **30s-Notice Receiver Fan-In Peer-Drain Law (`eviction_models.py:async_peer_drain_time_s`, Lean 4 `async_drain_feasible_within_notice_window` & `multi_az_fan_in_drain_invariant`):**
  $$T_{\text{drain}} = \max(t_{\text{D2H}}, t_{\text{RDMA}}) + 0.60\min(t_{\text{D2H}}, t_{\text{RDMA}}) + t_{\text{commit}}, \quad t_{\text{RDMA}} = \frac{S_{\text{node}}}{B_{\text{RDMA}}}\max\!\left(1, \frac{n_{\text{evict}}}{n_{\text{surv}}}\right)$$
  Proves $M \ge 2$ AZs keeps fan-in $\le 1$ (`14.20s < 30s`), whereas $M = 1$ drives fan-in to `3.92×` (`41.93s > 30s`).
- **Online Recursive Hawkes Eviction-Wave Filter (`eviction_models.py:HawkesIntensityFilter`):**
  Exact $O(1)$-per-event update $R(t) = R(t^-) e^{-\gamma \Delta t} + \Delta N(t)$, $\hat{\lambda}(t) = \mu_0 + \eta \gamma R(t)$ classifying cloud spot clusters into `Calm / Elevated / Wave-Storm` regimes.
- **Finite-Horizon Bellman On-Demand Fallback Solver (`mdp_solver.py:solve_correlated_spot_mdp`, Lean 4 `bellman_fallback_deadline_feasibility_invariant`):**
  Exact backward DP (`max_bellman_residual = 1.46e-11`) with inductive deadline-feasibility guarantee $r' \le N\Delta$, minimizing `$/useful-FLOP` under arbitrary spot discounts and SLA slack.
- **Exact Multi-AZ Variance Reduction & Buddy-Ring Allocator (`mdp_solver.py:optimize_multi_az_corr_spread`, Lean 4 `multi_az_variance_reduction_exact`):**
  Closed-form variance reduction ratio $\frac{M}{1 + (M - 1)\rho}$ paired with cross-AZ AllReduce overhead $\epsilon_{\text{AZ}}(M)$ and a bijective cross-AZ buddy ring for sub-30s peer-drain.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)

- **`kind`:** `regime_inversion`
  - **`strategy`:** Applying classical Young–Daly Poisson checkpoint interval ($\tau_{\text{YD}} = \sqrt{2\delta/\bar{\lambda}}$) without 30s preemption-notice drain or Hawkes intensity adaptation.
  - **`breaks_at`:** Under self-exciting Hawkes cascades ($\eta = 0.72$, $\gamma = 30\text{ hr}^{-1}$) + Weibull AZ waves ($\beta = 0.75$), Young–Daly suffers **`1,748.1` node-hrs rollback** (`58×` MDP), collapses goodput to **`62.6%`**, misses the `132h` SLA **`100%`** of runs (`191.8h` wall), and inflates cost to **`$1.922`/uGPU-hr (`1.67×` MDP)**.
  - **`salvage`:** Periodic background checkpointing remains necessary for unannounced hard faults (`8/50,000` node-hr MTBF), but only as an async low-frequency cold tier (`30 / 15 / 7 min`) behind 30s-notice peer-drain.
  - **`closeness`:** Valid only for independent Poisson unannounced hardware faults ($\eta = 0, \lambda_{\text{wave}} = 0, W_{\text{notice}} = 0$) as analyzed in `async-checkpoint-recovery/`.

- **`kind`:** `known_barrier`
  - **`strategy`:** Running static fixed-world-size ($N_{\text{req}} = N$) spot training where any single preempted node stalls the entire cluster until reprovisioned.
  - **`breaks_at`:** At $N = 64$ nodes, single-step survival collapses to $0.98^{64} = 0.2745$ (vs. `1.0000` elastic), and repeated `8–40 min` reprovisioning + `300s` cold NCCL restarts destroy **`64.0%` of progress** (`36.0%` goodput, `4,080.0` node-hrs rollback, `334.1h` wall time, `0%` SLA, `$2.740`/uGPU-hr).
  - **`salvage`:** Fixed-rank execution is only safe on Pure On-Demand nodes (`99.8%` goodput) or tiny spot jobs ($N \le 2$ nodes).
  - **`closeness`:** Switching to elastic world-size scaling ($N_{\min} = 50\%$, `12s` in-situ NCCL rebind + gradient-accumulation/LR rescaling) immediately lifts goodput from `36.0%` to `95.0%`.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Triggering synchronous PFS emergency checkpoints upon receiving a `30s` cloud preemption warning.
  - **`breaks_at`:** Deterministically exceeds `W_notice = 30s` whenever `n_evict * S_node > W_notice * B_pfs` (`10+` nodes raw, or **`8+` nodes** under $\log_2$ metadata contention: `38.7s` @ 8 nodes, `84.8s` @ 16 nodes, `319.7s` @ 51 nodes), causing **`47.4` SIGKILL-corrupted checkpoints/run**, `699.9` node-hrs rollback, `0%` SLA (`140.4h`), and `$1.401`/uGPU-hr.
  - **`salvage`:** Works only for isolated 1–4 node evictions (`6.7s–21s < 30s`) or AWS `120s` notice windows with small waves ($\le 16$ nodes).
  - **`closeness`:** Replacing shared PFS with $O(1)$-per-node **double-buffered D2H + cross-AZ peer RDMA drain** drops emergency drain to **`14.20s < 30s`** regardless of cluster size.

- **`kind`:** `counterexample`
  - **`strategy`:** Placing 100% of spot replicas in a single Availability Zone ($M = 1$) to eliminate `1.74%–3.86%` cross-AZ AllReduce communication overhead.
  - **`breaks_at`:** Under an `80%` simultaneous AZ eviction wave (`51/64` nodes), surviving spot capacity collapses to `20% < 50%` $N_{\min}$ and receiver NIC fan-in spikes to **`3.92×`** (`41.93s > 30s`), causing **`20.1` SIGKILL-corrupted wave drains/run**, `251.6` node-hrs rollback (`8.4×` MDP), **`2.17×` higher OD burn** (`6.3%` vs. `2.9%`), `3.48×` higher variance vs. 4-AZ, `$1.247`/uGPU-hr (`+8.6%` over MDP), and `83.3%` SLA compliance under tight `127h` deadlines.
  - **`salvage`:** Single-AZ placement ($M^* = 1$) is optimal only in the degenerate zero-wave regime ($\lambda_{\text{wave}} = 0$).
  - **`closeness`:** Spreading across just **$M^* = 2$ AZs** (`MultiAZ-CorrSpread`) cuts single-wave loss to `40%` (leaving `60% > 50%` $N_{\min}$), restores fan-in $\le 1$ (`14.20s < 30s`), and saves `$0.099`/uGPU-hr over Single-AZ despite `1.74%` cross-AZ comm overhead.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `CorrelatedSpot-MDP-Elastic` to **heterogeneous GPU spot fleets** (mixing H100, H200, and A100 spot pools across regions with dynamic pipeline-parallel stage rebalancing).
- [ ] Couple `MultiAZ-CorrSpread` with **DiLoCo local-SGD islands** (`diloco-demo-comms/`) to reduce cross-AZ communication overhead $\epsilon_{\text{AZ}}(M)$ from `1.74%–3.86%` to `< 0.3%`, unlocking $M^* = 4$ AZs with zero SIGKILLs and `3.48×` variance reduction.
- [ ] Incorporate **live cloud spot price spikes** (joint price-and-eviction Markov-modulated Hawkes process) into the Bellman stage cost.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.12.2 (Correlated Cloud Spot/Preemptible Training MDP & Multi-AZ Diversification):** `[Empirical Note — Promising / Not Promising]` Extending `async-checkpoint-recovery/` to correlated Hawkes + Weibull cloud eviction waves (`spot-preemptible-training-mdp/`, 9 pure Lean 4.36.0 core theorem groups, `0 sorry`), **`CorrelatedSpot-MDP-Elastic` + `MultiAZ-CorrSpread`** cuts `$/useful-GPU-hr` by **`3.05×` (`-67.3%`, `$1.148` vs. `$3.508` Pure On-Demand)** at **`95.0%` goodput** and **`100%` deadline compliance** (`2.25×–3.40×+` cheaper across `60%–75%` spot discounts, `14.20s < 30s` cross-AZ peer-drain, `2.9%` OD fallback, max Bellman residual `1.46e-11`). Four concrete dead ends are falsified: **Young–Daly Poisson** collapses to `62.6%` goodput (`0%` SLA, `1,748` node-hrs rollback), **static fixed-rank spot** loses `64.0%` of progress (`36.0%` goodput, `0%` SLA), **synchronous PFS on 30s notice** exceeds `30s` at $\ge 8$ nodes (`47.4` SIGKILLs/run, `0%` SLA), and **single-AZ spot placement** suffers `3.92×` peer-drain fan-in saturation (`41.93s > 30s`, `20.1` SIGKILLs/run, `2.17×` OD burn).
