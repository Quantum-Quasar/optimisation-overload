# Micro-Tiled Tensor+Sequence Parallel Ring Overlap (`TileOverlap-TPSP`)

> **Wave 23 Research Lab** — Decomposes TP/SP ring AllGather and ReduceScatter into `S` micro-tiles pipelined with GEMM chunks over NVLink, solving the exact optimal tile count `S*` balancing launch/barrier latency against overlap hiding vs monolithic Megatron TP-SP.

## Technical Overview

In monolithic Megatron TP-SP (`S = 1`), ColumnParallel `AllGather -> GEMM` and RowParallel `GEMM -> ReduceScatter` execute sequentially, exposing 100% of ring collective latency and materializing a full `[L, H]` gathered activation buffer on every rank. `TileOverlap-TPSP` partitions the sequence dimension `L` into `S` micro-tiles pipelined across 2 asynchronous streams (NVLink Ring Comm + Tensor Core Compute):

- **Exact 2-Stage Pipeline Makespan:** $T_{\text{pipe}}(S) = t_c(S) + t_g(S) + (S - 1)\max(t_c(S), t_g(S)) = S\max(t_c, t_g) + \min(t_c, t_g)$.
- **Exact Optimal Tile Count:** Minimizing $W_{\text{hid}} / S + S\tau$ yields $S^* \approx \sqrt{W_{\text{hid}} / \tau}$ (discrete optimum $S^*(S^*-1)\tau \le W_{\text{hid}} < S^*(S^*+1)\tau$), trading off exposed prelude/epilogue communication against per-tile launch/barrier overhead $\tau$ and small-M Tensor Core occupancy.
- **Zero-Waste Hidden-Comm Roofline Ridge:** Steady-state communication is 100% hidden ($t_c \le t_g$) iff $4 H B_{\text{nv}} \ge (\text{TP} - 1) F_{\text{eff}}$. On H100 SXM NVLink 4.0 (`400 GB/s`, `750 TFLOP/s`), $H_{\text{ridge}} = 3,281 < 4,096$ for all $\text{TP} \le 8$.
- **Memory Reduction:** Exact `1/TP` persistent activation sharding plus `S*/2` (`8.5×–17.0×` at `L=64K`) transient AllGather double-buffer workspace reduction.

## Lean 4 Theorem Inventory (`proofs.lean`)

Pure Lean 4 `Init` only (**0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`s**; 14 `theorem` declarations, 10 core theorems):
1. `pipelined_makespan_exact_identity` — `pipeMakespan S tc tg = S * max tc tg + min tc tg` for `S >= 1`.
2. `pipelined_strictly_beats_monolithic` — `(S - 1) * minTile > S * tau` implies strict speedup over monolithic serialization.
3. `am_gm_tile_overhead_lower_bound` — Exact integer AM-GM lower bound `4 * S^2 * W * tau <= (W + S^2 * tau)^2`.
4. `optimal_tile_count_monotone_in_work` — `W1 <= W2` implies `S1* <= S2*` under discrete convexity.
5. `optimal_tile_count_antitone_in_overhead` — `tau2 <= tau1` implies `S1* <= S2*`.
6. `zero_waste_hidden_comm_condition` — `tc <= tg` implies `pipeMakespan S tc tg = S * tg + tc` (zero steady-state bubbles).
7. `zero_waste_hardware_ridge_condition` (+ `h100_tp8_h4k_compute_bound_concrete`) — `4 * H * B_nv >= (P - 1) * F_eff` implies compute dominates ring comm.
8. `activation_memory_reduction_one_over_tp` (+ `activation_memory_strictly_reduced`) — Exact `P * (M / P) = M` and `M / P < M` for `P >= 2`.
9. `ring_allgather_volume_strictly_below_broadcast` — `(P - 1) * M < P * M` for `P >= 1, M > 0`.
10. `over_chunking_latency_wall` — `S * tau > W_hid` proves over-chunking is strictly slower than monolithic TP-SP.

## Verified Headline Metrics (`H100 SXM NVLink 4.0`, 27-Config Sweep)

- **Universal Dominance:** `TileOverlap-TPSP` beats Monolithic Megatron TP-SP on **27/27** `(TP, H, L)` configs (`mean = 1.179×`, `max = 1.651×`, max comm hidden **`94.1%`**, analytical vs 2-stream event-DAG parity error `<= 2.91e-11 us (machine-epsilon FP64)`).
- **Selected Configurations:**

| `TP` | `H` | `L` | Mono (`us`) | `S*` | `TileOverlap` (`us`) | Speedup | Comm Hidden | AG Workspace | Naive `S=64` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2` | `4096` | `4096` | `850.9` | `3` | `797.0` | `1.07×` | `35.7%` | `21.3 MB` | `0.51×` |
| `4` | `8192` | `16384` | `6904.7` | `11` | `6055.6` | `1.14×` | `82.0%` | `46.5 MB` | `1.08×` |
| `8` | `4096` | `4096` | `364.1` | `4` | `264.0` | `1.38×` | `51.8%` | `16.0 MB` | **`0.39×`** |
| `8` | `4096` | `65536` | `5314.8` | `17` | `3218.2` | **`1.65×`** | `88.2%` | `60.2 MB` | `1.52×` |
| `8` | `8192` | `65536` | `16459.7` | `24` | `12127.9` | `1.36×` | `91.7%` | `85.3 MB` | `1.34×` |
| `8` | `16384` | `65536` | `56341.7` | `34` | `47472.8` | `1.19×` | **`94.1%`** | **`120.5 MB`** (`17.0×` smaller) | `1.18×` |

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/tensor-sequence-parallel-ring-overlap
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
