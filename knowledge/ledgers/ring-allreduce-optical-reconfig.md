# Ledger: Topology-Aware Collective Scheduling for 100K-GPU Hybrid NVLink/Clos + OCS Clusters
- **Directory:** `ring-allreduce-optical-reconfig/`
- **Audit Section(s):** `Wave 17 / Section 4.4`
- **Verification Contract:** `python3 ring-allreduce-optical-reconfig/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `OCS-EpochSched` (Epoch-Batched OCS + Hybrid Clos Fallback) | `[PROMISING]` | Mixed 100K stream @ 2 ms MEMS: `4741.43 ms` (**2.19x** vs Hierarchical-2D-Clos `10360.33 ms`, **1.52x** vs Naive-PerStep-OCS `7195.83 ms`, **7.01x** vs Static-Clos-Ring `33227.53 ms`), MEMS reconfigs `1200 -> 10` (`-99.2%`). @ 10 ms MEMS: `4844.91 ms` (**3.47x** vs Naive OCS). Sparse MoE ($\alpha=1.3$): `3399.04 ms` (**2.39x** vs Clos, **1.99x** vs Ring). | Yes (`0` byte mismatches, FP64 err `3.55e-15`, 8 Lean 4 `Init` theorems) | Requires epoch demand stability across $E \ge 5$ collectives and radix-feasible 1-hop optical degree $d \le R$. |
| `Hierarchical-2D-Clos` (NVLink + SOTA Clos Tree/2D-Ring) | `[MIXED]` | Mixed 100K stream: `10360.33 ms` (**3.21x** faster than Static-Clos-Ring; beats Naive-PerStep-OCS `16795.83 ms` by **1.62x** at 10 ms MEMS). Optimal for latency-bound collectives $M < M^*$. | Yes (`2*(P-1)/P` exact) | Bandwidth-capped by Clos oversubscription + ECMP (`20 GB/s` vs `48 GB/s` OCS) and hot-expert incast on Sparse MoE (`8129.03 ms`). |
| Naive Per-Collective OCS Switching Below $M^*$ (`E = 1`) | `[NOT PROMISING]` | At 2 ms MEMS on `4 MB` AllReduce, takes `2550.31 us` vs Clos `603.50 us` (**4.23x slower**). At 10 ms MEMS on mixed stream, wastes `12000.0 ms` on MEMS thrashing (`16795.83 ms`, **1.62x slower** than Clos). | Yes (closed-form $M^*$ + Lean 4 Thm 4) | Fails whenever $M < M^*(E=1)$ (`37.39 MB` @ 2 ms, `174.62 MB` @ 10 ms). |
| Unbalanced Sparse MoE AllToAll on Static 1D Ring | `[NOT PROMISING]` | Zipfian skew $\alpha = 1.3$ amplifies peak directed ring transit load by **17.54x** (`20.62x` at $\alpha = 1.6$), taking `56310.40 us/step` vs `OCS-EpochSched` `28325.31 us/step` (**1.99x slower**). | Yes (exact directed ring link solver) | Non-adjacent hot-expert flows traverse $O(P/4)$ intermediate hops, saturating transit links. |
| Optical Hop Inflation Past OCS Switch-Radix Limits (`h >= 3`) | `[NOT PROMISING]` | When active optical peers overflow switch radix $R$ forcing $h \ge \lceil B_{\text{ocs}} / B_{\text{clos}} \rceil = 3$ O-E-O hops, effective optical bandwidth drops `48.0 -> 16.0 GB/s` (`< 20.0 GB/s` Clos); `256 MB` AllReduce takes `36007.00 us` vs Clos `26339.00 us` (**1.37x slower**) and 1-hop `OCS-EpochSched` `11695.00 us` (**3.08x slower**). | Yes (Lean 4 Thm 7) | Multi-hop O-E-O divides optical bisection bandwidth by $h$, strictly inverting optical gain once $h \cdot B_{\text{clos}} \ge B_{\text{ocs}}$. |
| Flat 100K-GPU Static Clos 1D Ring-AllReduce | `[NOT PROMISING]` | `204,798` startup steps incur a `1228.79 ms` pure latency floor; `128 MB` AllReduce takes `1241.59 ms` vs Hierarchical-2D-Clos `13.27 ms` (**93.6x slower**) and `OCS-EpochSched` `6.09 ms` (**204.0x slower**). | Yes (Lean 4 Thm 8) | Flat $O(P)$ startup latency dominates transfer time by $>100\times$ at 100K-GPU scale. |

## Reusable Verified Primitives (For Other Problems)
- **Closed-Form OCS Amortization Break-Even Threshold `M*(E, T_reconfig)`**: `ClusterFabric.breakeven_message_mb` in `ring-allreduce-optical-reconfig/fabric.py`, machine-checked in `ocs_epoch_breakeven_dominance` & `epoch_amortization_monotone` (`proofs.lean`). Exact threshold separating Hybrid Clos fallback from epoch-batched optical circuit routing.
- **Exact Ring-AllReduce Volume Conservation & FP64 Parity Checker**: `verify_ring_allreduce_exactness` in `ring-allreduce-optical-reconfig/schedulers.py` and `ring_allreduce_exact_volume` / `ring_allreduce_per_rank_strict_bound` (`proofs.lean`) certifying `2*(P-1)/P` per-rank volume with `0` byte mismatches.
- **Radix-Constrained 1-Hop Heavy-Hitter Circuit Splitter**: `OCSEpochScheduler._radix_constrained_heavy_hitter_split` in `ring-allreduce-optical-reconfig/schedulers.py` plus `switch_radix_feasibility_and_hop_inversion` (`proofs.lean`), guaranteeing strict `h = 1` optical hops (`B_ocs = 48 GB/s`) while spilling tail flows concurrently onto electrical Clos.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Naive per-collective MEMS OCS reconfiguration (`E = 1`) without Clos fallback on small latency-bound collectives.
  - **`breaks_at`:** Exact threshold $M < M^*(E=1) = 37.39\text{ MB}$ at $T_{\text{reconfig}} = 2\text{ ms}$ (and $M < 174.62\text{ MB}$ at $T_{\text{reconfig}} = 10\text{ ms}$); on `4 MB` AllReduce at 2 ms MEMS, Naive OCS is `4.23x` slower than Clos (`2550.31 us` vs `603.50 us`).
  - **`salvage`:** 1-hop 2D optical torus transfer kernel (`48 GB/s`, `2.0 us/step`) and exact `M*` threshold formula.
  - **`closeness`:** Revived either by epoch batching ($E \ge 20$, dropping $M^*$ to `4.80 MB` at 2 ms) + Hybrid Clos fallback (`OCS-EpochSched`), or by sub-`10 us` nanosecond optical switches (e.g., SOA/tunable-laser fabrics) where $M^*(E=1) < 3.5\text{ MB}$.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Routing unbalanced Zipfian Sparse MoE Expert-Parallel AllToAll over a static 1D ring topology.
  - **`breaks_at`:** Zipfian expert skew $\alpha \ge 1.3$ on `64` EP pods, where shortest-arc ring transit load amplifies peak directed link demand by `17.54x` (`20.62x` at $\alpha = 1.6$), running `1.99x` slower than `OCS-EpochSched` (`56310.40 us` vs `28325.31 us/step`).
  - **`salvage`:** Exact directed CW/CCW ring-load solver for verifying ring congestion bounds.
  - **`closeness`:** Static ring remains competitive only for uniform dense AllReduce (`skew = 0`, adjacent-only ring traffic) with hierarchical 2D decomposition.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Direct all-to-all optical circuit routing across $P > R$ pods without Clos spill or hierarchical 2D decomposition, forcing multi-hop O-E-O relaying.
  - **`breaks_at`:** Optical hop count $h \ge \lceil B_{\text{ocs}} / B_{\text{clos}} \rceil = 3$ (e.g., $P = 1,600$ pods over radix-$R$ OCS with $B_{\text{ocs}} = 48\text{ GB/s}, B_{\text{clos}} = 20\text{ GB/s}$), where effective optical bandwidth drops to $48 / 3 = 16\text{ GB/s} < 20\text{ GB/s}$ Clos (`36007.00 us` vs Clos `26339.00 us`, `1.37x` slower on `256 MB` AllReduce).
  - **`salvage`:** `hop_inversion_threshold()` and Lean 4 Theorem 7 (`switch_radix_feasibility_and_hop_inversion`) as a hard admission guardrail (`h == 1` only).
  - **`closeness`:** Revived by keeping optical degree $d \le \min(G, R)$ strictly 1-hop (2D optical torus for AllReduce; heavy-hitter 1-hop matching + concurrent Clos tail for Sparse MoE).
- **`kind`:** `known_barrier`
  - **`strategy`:** Flat 1D Ring-AllReduce across all `102,400` GPUs over electrical Clos (`6.0 us` hop latency).
  - **`breaks_at`:** $P = 102,400$ ranks $\implies 2(P-1) = 204,798$ startup steps (`1228.79 ms` pure latency floor regardless of message size; `204.0x` slower than `OCS-EpochSched` on `128 MB` AllReduce).
  - **`salvage`:** Exact `2*(P-1)/P` bandwidth optimality holds inside small NVLink pods (`G = 64`) and along each axis of a 2D inter-pod torus (`40 x 40`).
  - **`closeness`:** Strictly dominated for any $P = G \cdot K$ with $G, K \ge 2$ (Lean 4 Theorem 8); always decompose hierarchically.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `OCS-EpochSched` to asynchronous double-buffered MEMS planes (overlapping mirror reconfiguration on Plane B while Plane A carries active collectives, hiding $T_{\text{reconfig}}$ when $T_{\text{reconfig}} \le T_{\text{epoch}}$).
- [ ] Co-schedule MoE expert-placement migration with optical circuit epochs to further cut hot-expert ingress skew below `1.5x` uniform.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.4:** `[Empirical Note — Promising]` `OCS-EpochSched` (epoch-batched 1-hop OCS + Hybrid Clos fallback at closed-form $M^*(E, T_{\text{reconfig}})$) delivers **2.19x** speedup over Hierarchical-2D-Clos and **1.52x–3.47x** over Naive-PerStep-OCS on 100K-GPU mixed LLM training (`2 ms..10 ms` MEMS, `-99.2%` MEMS reconfigs) and **2.39x** over Clos on skewed Sparse MoE AllToAll (`ring-allreduce-optical-reconfig/`).
- **Section 4.4:** `[Empirical Note — Not Promising / Falsified]` Naive per-collective MEMS OCS switching breaks below $M^*(E=1) = 37.39\text{ MB}$ (`2 ms` MEMS) / `174.62 MB` (`10 ms` MEMS), static 1D rings suffer `17.54x` transit load amplification on skewed MoE AllToAll ($\alpha = 1.3$), and radix-overflowed O-E-O optical relaying inverts below electrical Clos at $h \ge \lceil B_{\text{ocs}} / B_{\text{clos}} \rceil = 3$ hops (`ring-allreduce-optical-reconfig/`).
