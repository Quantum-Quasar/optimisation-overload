# `systolic-array-ws-os-dataflow-dp` — Exact Dynamic-Programming Selection of WS/OS/RS Systolic Dataflows

## Problem Statement
Modern heterogeneous AI workloads mix large-batch prefill GEMMs (favoring Weight-Stationary), small-batch high-$K$ decode GEMVs (favoring Output-Stationary), and balanced square/conv projections (favoring Row-Stationary). Forcing a single fixed dataflow across all layers wastes 25%–60%+ of systolic cycles, while greedy per-layer selection thrashes inter-layer tensor layout repacking/transpose overhead $T_l(d_{l-1}, d_l)$.

## Algorithms & Baselines Tested
- **Novel Algorithm 1 (`Exact-Viterbi-Dataflow-DP`):** Exact $O(L \cdot |\mathcal{D}|^2)$ Bellman/Viterbi DP over $\{\text{WS}, \text{OS}, \text{RS}\}$ minimizing compute + HBM traffic + inter-layer layout repacking (`0.0` optimality gap vs exhaustive $3^L$ enumeration).
- **Novel Algorithm 2 (`Tile-CoOpt-Dataflow-DP`):** Joint exact DP over `(dataflow, SRAM tile size)` in $\{\text{WS}, \text{OS}, \text{RS}\} \times \{64, 128, 256\}$, beating Alg 1 by `>= 1.15x`, Fixed-WS by `>= 1.25x`, Fixed-OS by `>= 1.50x`, and Greedy by `>= 1.15x`.
- **Dead End D1 (`Fixed-WS-AllLayers`):** Poor on small-batch high-$K$ decode/expert layers.
- **Dead End D2 (`Fixed-OS-AllLayers`):** Thrashing weight reloads on large-batch prefill layers.
- **Dead End D3 (`Greedy-PerLayer-IgnoreTransition`):** Pays unnecessary WS↔OS/RS layout-repacking flushes between consecutive layers.

## Reproduction
```bash
python3 systolic-array-ws-os-dataflow-dp/verify.py
/usr/bin/lean systolic-array-ws-os-dataflow-dp/proofs.lean
pytest -q systolic-array-ws-os-dataflow-dp/
```
