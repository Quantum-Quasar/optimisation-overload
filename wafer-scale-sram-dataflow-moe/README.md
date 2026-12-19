# `wafer-scale-sram-dataflow-moe`: Wafer-Scale On-Chip SRAM Spatial Dataflow for Ultra-Low-Latency MoE Decoding

Sparse Mixture-of-Experts (MoE) decoding at low batch sizes ($B \in \{1, 4, 16\}$) is severely memory-bandwidth bound on HBM3e GPUs: each active expert requires streaming tens of megabytes of weights across off-chip HBM (`390 fJ/bit`) at operational intensity $I = B \ll I^*$. This lab designs, proves in pure **Lean 4.36.0 core**, and simulates a **zero-HBM-traffic wafer-scale on-chip SRAM spatial dataflow** pairing **deadlock-free 1-VC XY-wormhole 2D mesh routing** with **weight-stationary systolic MoE pipelines**, while falsifying three concrete dead-end baselines.

## Novel Algorithms

1. **`XY-Wormhole-AffinityPlace` (`simulator.py`)**:
   - Places the $E=64$ experts on an $8 \times 8$ wafer mesh by sorting tiles by centrality (Manhattan distance to mesh center) and co-locating each high-frequency Zipfian expert with its strongest co-activated top-$k$ partner at Manhattan distance 1.
   - Enforces strict **1-VC Dimension-Order XY-wormhole routing** (forbidding $Y \to X$ turns), guaranteeing a strictly acyclic Channel Dependency Graph (0 deadlocks across 100% of workloads).
2. **`Systolic-WS-StreamMoE` (`simulator.py`)**:
   - Pins all 64 experts permanently in distributed on-chip SRAM (`48.0 GB` across 32 layers on a `64.0 GB` wafer), eliminating **100% of off-chip HBM weight traffic** (`0.0 B` vs `50.3–755.0 MB/layer` on HBM3e).
   - Overlaps wormhole token flit streaming directly into $128 \times 128$ weight-stationary systolic clusters (iso-compute `2.10 PFLOP/s` wafer vs `1.98 PFLOP/s` H100 FP8) with exact FP64 functional parity (`max_abs_err = 6.245e-17 < 1e-12`).

## Headline Quantitative Results (64-Expert SwiGLU MoE, Zipf $\alpha = 1.2$, Iso-Compute)

| Batch ($B$) | Wafer SRAM Latency | HBM3e GPU Latency | Speedup | Wafer HBM Weight Reads | GPU HBM Weight Reads | Memory Energy Reduction |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`2.70 µs`** | `27.02 µs` | **`10.02×`** | **`0.0 B`** | `50.3 MB` | **`38.97×`** |
| **4** | **`5.44 µs`** | `64.59 µs` | **`11.88×`** | **`0.0 B`** | `176.2 MB` | **`38.97×`** |
| **16** | **`16.62 µs`** | `117.17 µs` | **`7.05×`** | **`0.0 B`** | `352.3 MB` | **`38.94×`** |
| **64** | **`57.50 µs`** | `237.37 µs` | **`4.13×`** | **`0.0 B`** | `755.0 MB` | **`38.91×`** |

### Routing & Placement Falsification Summary
- **Deadlock Test (`F1`)**: `XY-Wormhole` delivers `4/4` packets (`0` deadlocks); `Adaptive-1VC` hits a deterministic **4-cycle deadlock** (`E -> N -> W -> S -> E`, `0/4` delivered).
- **Placement (`F2`, $B=64, \alpha=1.2$)**: `XY-Wormhole-AffinityPlace` cuts average hops from `6.37` to **`4.20`** (`-34.1%`), peak link load from `216` to **`152` flits** (`-29.6%`), and NoC makespan from `254` to **`191` cycles** (`-24.8%`).
- **SRAM Capacity `breaks_at`**: On a `64.0 GB` wafer holding `48.0 GB` of pinned FP8 MoE weights, zero-spill KV capacity caps batch size at **`B_max(8K) = 64`** and **`B_max(32K) = 16`**.

## Formal Proofs
- `PROOFS.md`: Complete derivations for all 11 theorems.
- `proofs.lean`: Machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms).

## Reproduction Commands
```bash
/usr/bin/lean wafer-scale-sram-dataflow-moe/proofs.lean
python3 wafer-scale-sram-dataflow-moe/simulator.py
python3 wafer-scale-sram-dataflow-moe/verify.py
pytest -q wafer-scale-sram-dataflow-moe/tests
```
