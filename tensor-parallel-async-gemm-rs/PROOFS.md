# Proofs & Complexity Derivations: `tensor-parallel-async-gemm-rs`

All 10 core structural theorems are machine-checked in Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Exact Tile-Partitioned Matrix Multiplication Parity
For an MLP block $H = X W_1, Y = H W_2$ across $T$ TP ranks:
- **Swizzled AllGather + ColGEMM:** Partitioning $X$ by rows into $T$ shards $X_0, \dots, X_{T-1}$ and $W_1$ by columns into $W_{1,0}, \dots, W_{1,T-1}$, rank $r$ computes $X_{(r-s)\bmod T} W_{1,r}$ in ring order (`swizzled_ring_shard_coverage`). Since row-blocks are disjoint, reconstructing $H$ yields bit-exact `0.000e+00` FP64 parity.
- **Flux Tile-Pipelined RowGEMM + ReduceScatter:** Splitting $M$ into $S$ tiles of $M/S$ rows (`tile_partition_sum_conservation`), each tile's partial sums across $T$ ranks are reduced additively (`reduce_scatter_add_assoc_comm`), yielding `4.094e-16` FP64 relL2 parity.

## 2. Pipelined Overlap vs. Synchronous TP Barrier Bubble (F1)
Let $T_g$ and $T_r$ be per-tile RowGEMM compute and ReduceScatter times across $S$ tiles, and $B > 0$ be the synchronous TP barrier latency:
- **Sync-TP (F1):** $T_{\text{F1}} = S T_g + S T_r + B$ (`sync_tp_barrier_strictly_worse`).
- **Flux-TilePipe-GEMM-RS (C1):** $T_{\text{C1}} = T_g + (S-1)\max(T_g, T_r) + T_r < T_{\text{F1}}$ for all $S \ge 2$ (`flux_tilepipe_beats_sync_barrier`). When $T_r \le T_g$, $T_{\text{C1}} = S T_g + T_r$, exposing only a $1/S$ tail drain (`flux_perfect_interior_overlap`, `92.37%` RS hidden at $S=16$).
- **AsyncTP-Full (C2):** Pairing $T$-stage swizzled AG+ColGEMM (`asynctp_ag_stage_overlap`, 0% AG stall) with Flux RowGEMM+RS hides `96.51%` of all TP collectives (`17.422 ms` vs `26.223 ms`, `1.51x` speedup).

## 3. Over-Tiling Failure Mode (F2)
Increasing tiles from $S=16$ (256 rows/tile, 100% Tensor Core utilization) to $S=256$ (16 rows/tile) causes two compounding penalties:
1. Per-tile NVLink signal overhead scales linearly: $S_1 L < S_2 L$ (`overtiled_launch_blowup`, `460.8 us` vs `28.8 us` per layer).
2. Tensor Core utilization collapses to `35%`, more than doubling GEMM time (`overtiled_tc_util_penalty`), inflating 32-layer step time to `33.059 ms` (`1.90x` slower than AsyncTP-Full and `1.26x` slower than Sync-TP).
