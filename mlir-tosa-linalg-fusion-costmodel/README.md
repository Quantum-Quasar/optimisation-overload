# MLIR TOSA/Linalg Multi-Op Loop Fusion Cost Model

Analytical roofline + memory-reuse + register-pressure cost model and DP fusion partitioner for MLIR Linalg/TOSA pipelines, preventing register-spill regressions on H100-class GPUs.

## Pathways Evaluated
1. **Novel Algorithm 1 — `Roofline-RegPressure-DAG-CostModel` (`[PROMISING]`):** Jointly models HBM intermediate reuse, register-driven warp occupancy, and local-memory spill latency (`>255` regs/thread).
2. **Novel Algorithm 2 — `Pareto-Bounded-DP-Fusion-Partitioner` (`[PROMISING]`):** Exact $O(N^2)$ DP partitioner with hard spill guardrail achieving `0` register spills, `0` regressions vs unfused, `>=1.6x` speedup over unfused MLIR, and `>=1.5x` over greedy fusion.
3. **Dead End D1 — `Unfused-Op-By-Op-MLIR` (`[NOT PROMISING]`):** Materializes every intermediate tensor to HBM (`>=1.6x` slower).
4. **Dead End D2 — `Greedy-Maximal-Fusion` (`[NOT PROMISING]`):** Blindly fuses 6–8 op residual/norm/softmax chains past 255 regs/thread, causing severe local-memory spills and latency regressions worse than unfused execution.
5. **Dead End D3 — `Traffic-Only-Fusion-Heuristic` (`[NOT PROMISING]`):** Optimizes HBM tensor bytes while ignoring register spills and occupancy collapse, suffering the same regressions as greedy fusion.

## Reproduction
```bash
/usr/bin/lean mlir-tosa-linalg-fusion-costmodel/proofs.lean
python3 mlir-tosa-linalg-fusion-costmodel/verify.py
pytest -q mlir-tosa-linalg-fusion-costmodel/
```
