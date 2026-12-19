# CUTLASS Grouped GEMM Dynamic Tile-Size Selection for Skewed MoE Expert Token Counts

## Problem Statement
Skewed Zipfian MoE routing produces wildly heterogeneous expert token counts $M_e$ within a single layer (ranging from $M_e < 8$ on cold experts to $M_e > 400$ on hot experts). Static CUTLASS Grouped GEMM tiles face a fundamental dilemma: large $B_M = 128$ wastes $> 45\%$ of MMA FLOPs on padded rows for small experts, while small $B_M = 16$ destroys arithmetic intensity and blows up HBM weight traffic on hot experts.

## Algorithms & Baselines
- **Novel Algorithm 1 (`Bucketed-MultiTile-GroupedGEMM`):** Selects per-expert roofline-optimal $B_M \in \{16, 32, 64, 128\}$ and dispatches bucketed persistent grouped kernels.
- **Novel Algorithm 2 (`CostModel-SplitK-WaveBalanced-GroupedGEMM`):** Jointly selects per-expert $(B_M, \text{split\_k})$ in a single persistent launch with LPT SM wave scheduling, achieving `>= 1.40x` speedup over static `BM=128`, `>= 1.30x` over static `BM=16`, and `>= 2.00x` over sequential launches with exact FP64 parity (`< 1e-12`).
- **Dead End D1 (`Static-LargeTile-BM128`):** Falsified by `>= 45%` MMA row-padding waste.
- **Dead End D2 (`Static-SmallTile-BM16`):** Falsified by `>= 1.35x` HBM weight-read traffic blowup.
- **Dead End D3 (`Sequential-PerExpert-Launch`):** Falsified by per-expert launch overhead and SM wave stalls (`>= 2.00x` slower).

## Reproduction
```bash
/usr/bin/lean moe-grouped-gemm-cutlass-tile/proofs.lean
python3 moe-grouped-gemm-cutlass-tile/verify.py
pytest -q moe-grouped-gemm-cutlass-tile/
```
