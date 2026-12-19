# `hierarchical-ring-tree-topo-opt/` — Topology-Aware Dragonfly / Rail-Optimized Fat-Tree Collective Synthesis

## Problem Statement
Multi-tenant AI clusters built on Rail-Optimized Fat-Trees and Dragonfly fabrics suffer severe cross-spine / global optical link congestion under co-resident noisy-neighbor jobs. Topology-agnostic rings (`F1`) flood spine links with $O(N)$ cross-spine flows, while static shortest-path ECMP trees (`F2`) collide with hot background links and inflate p99 collective latency by $15\times$–$20\times$.

## Tested Pathways
- **A1 (Novel — PROMISING):** `Rail-Local-Hierarchical-RingTree` — 3-tier synthesis (intra-node NVLink RS/AG $\to$ rail-local leaf ring $\to$ min-cut inter-group tree) cutting cross-spine volume by **9.12x**.
- **A2 (Novel — PROMISING):** `Congestion-Aware-Adaptive-UGAL-RailTree` — Water-fills Tier-3 inter-group traffic away from congested spine/global links via adaptive rail-shifting / UGAL indirect detours, holding max link utilization at **0.78** under 60% noisy-neighbor background load.
- **F1 (Falsified — NOT PROMISING):** `Flat-Rank-Order-Ring` — Crosses spine on every hop ($1022$ hops at $N=512$), saturating links to $2.73\times$.
- **F2 (Falsified — NOT PROMISING):** `Static-ECMP-Tree` — Hash collisions on hot spine/global links push utilization to $2.22\times$ and Dragonfly p99 to `61.04 ms`.

## Headline Quantitative Results (N=512 GPUs, 128 MB AllReduce, 60% Noisy-Neighbor Load)
| Topology | F1 Flat Ring (ms / util) | F2 Static ECMP (ms / p99 / util) | A1 Hier RailTree (ms / util) | A2 Adaptive UGAL (ms / p99 / util) | A2 vs F1 | A2 vs F2 (mean / p99) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rail-Optimized Fat-Tree | 51.62 / 2.73 | 30.39 / 40.28 / 2.22 | 2.57 / 1.10 | **2.36 / 2.40 / 0.78** | **21.88x** | **12.88x / 16.78x** |
| Dragonfly (8 groups) | 78.64 / 2.73 | 46.06 / 61.04 / 2.22 | 3.33 / 1.10 | **3.01 / 3.06 / 0.78** | **26.13x** | **15.31x / 19.95x** |

- **Exactness:** 3-tier FP64 parity `2.49e-14` max abs error (`5.57e-16` relL2) across 256 GPUs.
- **Formal Proofs:** 9 theorems verified in pure Lean 4.36.0 (`proofs.lean`, 0 `sorry`, 0 custom axioms).

## Reproduction
```bash
/usr/bin/lean hierarchical-ring-tree-topo-opt/proofs.lean
python3 hierarchical-ring-tree-topo-opt/verify.py
pytest -q hierarchical-ring-tree-topo-opt/
```
