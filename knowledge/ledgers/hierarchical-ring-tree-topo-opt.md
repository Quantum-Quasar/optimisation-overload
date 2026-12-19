# Ledger: Topology-Aware Dragonfly & Rail-Optimized Fat-Tree Collective Synthesis
- **Directory:** `hierarchical-ring-tree-topo-opt/`
- **Audit Section(s):** `Wave 35 — Topology-Aware Collective Synthesis`
- **Verification Contract:** `python3 hierarchical-ring-tree-topo-opt/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `A1: Rail-Local-Hierarchical-RingTree` | `[PROMISING]` | **9.12x** lower cross-spine traffic; **2.57 ms** (Fat-Tree) & **3.33 ms** (Dragonfly) at 60% bg load | Yes (`5.57e-16` relL2) | Static Tier-3 rail assignment still hits $u=1.10$ under skewed 60% bg load |
| `A2: Congestion-Aware-Adaptive-UGAL-RailTree` | `[PROMISING]` | Caps max link utilization at **0.78**; **21.88x / 26.13x** faster than F1; **16.78x / 19.95x** better p99 than F2 | Yes (`5.57e-16` relL2) | Fails only if all spine/global links are uniformly saturated ($>85\%$) |
| `F1: Topology-Agnostic Flat Ring` | `[NOT PROMISING]` | **51.62 ms** (Fat-Tree) / **78.64 ms** (Dragonfly); $u=2.73$; 1022 cross-spine hops | Yes | Every ring hop crosses oversubscribed spine/global links |
| `F2: Static Single-Shortest-Path ECMP Tree` | `[NOT PROMISING]` | **40.28 ms** (Fat-Tree) / **61.04 ms** (Dragonfly) p99; $u=2.22$ under 60% bg load | Yes | ECMP hash collisions pile elephant flows onto hot noisy-neighbor links |

## Reusable Verified Primitives (For Other Problems)
- **`3-Tier Locality-First Reduction Hierarchy`**: Intra-node NVLink RS/AG before NIC egress cuts cross-spine volume by $k\times$ (`proofs.lean::hierarchical_cross_spine_reduction`) with exact sum conservation (`three_tier_exact_sum_conservation`). Lives in `hierarchical-ring-tree-topo-opt/simulator.py::verify_three_tier_exactness`.
- **`UGAL Water-Filling Congestion Detour`**: Shifts Tier-3 inter-group traffic onto least-loaded links, keeping utilization strictly below capacity (`proofs.lean::adaptive_waterfill_stays_below_capacity`). Lives in `hierarchical-ring-tree-topo-opt/simulator.py::simulate_topology_collective`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Topology-agnostic flat rank-order Ring AllReduce (`F1_Flat_Ring`) across 512 GPUs on Fat-Tree/Dragonfly.
  - **`breaks_at`:** Any multi-node cluster ($N \ge 16$) with oversubscribed spine/global links; at $N=512$, incurs $1022$ cross-spine hops and $2.73\times$ oversubscription ($21.88\times$–$26.13\times$ slower than A2).
  - **`salvage`:** Ring scheduling logic remains optimal *inside* Tier-1 intra-node NVLink and Tier-2 same-rail leaf rings.
  - **`closeness`:** Only viable on full-bisection non-blocking single-switch domains with zero background traffic.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Static oblivious shortest-path ECMP Tree (`F2_Static_ECMP_Tree`) without link-telemetry congestion awareness.
  - **`breaks_at`:** Skewed multi-job background load $\rho_{\text{bg}} \ge 0.35$ with ECMP hash collision fan-in $k \ge 2$ ($u=2.22$, $61.04\text{ ms}$ Dragonfly p99).
  - **`salvage`:** Logarithmic tree hop count $2\lceil\log_2 N\rceil$ is reusable once paired with congestion-aware adaptive routing.
  - **`closeness`:** Works only on dedicated single-tenant clusters with zero noisy neighbors and perfect hash dispersion.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Integrate real-time ECN/INT switch telemetry with A2 UGAL rail-shifting for 16K-GPU multi-tenant Dragonfly+ fabrics.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 35 (Topology-Aware Collectives):** `[Empirical Note — Promising]` 3-tier locality-first + adaptive UGAL rail-shifting cuts cross-spine volume 9.12x and speeds up p99 by 16.8x–20.0x vs ECMP under 60% noisy-neighbor load (9 Lean 4 theorems). `[Empirical Note — Not Promising]` Static ECMP collapses at $\rho_{\text{bg}} \ge 0.35$ due to hash collisions.
