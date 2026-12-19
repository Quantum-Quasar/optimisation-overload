# Formal Derivations & Proofs: `flex-attention-block-mask-sparsity`

All 10 tile-partition, BCSR compression, dual-stream fast-path, and coarse-block inflation theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms)** in `proofs.lean`.

## 1. Exact Three-Way Tile Partition & Dual-Stream Fast Path
Every $T \times T$ tile grid ($T = N / B$) partitions disjointly into `empty`, `full`, and `partial` tiles (`three_way_tile_partition`: `active + empty = T * T`).
- For causal attention at $T = 512$ ($N = 64\text{K}, B = 128$), `full + T = active` (`causal_full_plus_diag_eq_active`) and strictly over `99%` of active tiles are `FULL` (`causal_64k_over_99pct_full_tiles`), so routing `FULL` tiles to the mask-free TensorCore fast path strictly beats single-list masked execution (`dual_stream_strictly_beats_single_list`).
- Dual-stream BCSR metadata `4 * (2 * (T + 1) + active)` compresses the dense $N \times N$ boolean mask by `> 8000x` at $N = 64\text{K}, B = 128$ (`causal_64k_bcsr_compression_gt_8000x`).

## 2. Topology-Specific Sparsity & Coarse-Block Inflation
- **Document Packing:** $K$ equal documents of $D$ blocks each (`T = K * D`) reduce active tiles by at least an exact factor of $K$ (`doc_packed_K_fold_reduction`).
- **Sliding Window:** Width $w < T$ blocks/row executes at most $T \cdot w < T^2$ tiles (`sliding_window_strictly_fewer_tiles`), eliminating `> 93%` of dense tiles at $N=64\text{K}, W=4096, B=128$ (`sliding_window_64k_over_93pct_savings`).
- **Coarse Block Inflation:** Whenever $B_{\text{coarse}} \ge 2 D$, a single coarse block covers $\ge 4 D^2$ elements (`coarse_block_inflates_work`), proving why $B = 1024$ wastes `3.8x–4.0x` FLOPs on $D = 512$ masks while adaptive selection dominates (`adaptive_blocksize_dominates`).

## 3. Machine-Checked Theorem Index (`proofs.lean`)
1. `three_way_tile_partition`
2. `causal_full_plus_diag_eq_active`
3. `causal_64k_over_99pct_full_tiles`
4. `causal_64k_bcsr_compression_gt_8000x`
5. `doc_packed_K_fold_reduction`
6. `sliding_window_strictly_fewer_tiles`
7. `sliding_window_64k_over_93pct_savings`
8. `dual_stream_strictly_beats_single_list`
9. `coarse_block_inflates_work`
10. `adaptive_blocksize_dominates`
