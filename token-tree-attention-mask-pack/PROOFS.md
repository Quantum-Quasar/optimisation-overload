# Proofs: Compact Bitmask-Packed Tree-Attention (`token-tree-attention-mask-pack`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Bit-Packing Exactness & Compression
- **Theorems (`uint64_words_le_four`, `bit_index_roundtrip`, `bit_offset_lt_64`)**: Every speculative tree with $N \le 256$ nodes fits in $\lceil N / 64 \rceil \le 4$ `uint64` words per node, with an exact bijection `64 * (j / 64) + j % 64 = j`.
- **Theorems (`mask_memory_16x_compression_256`, `zero_padding_waste`)**: At $N = 256$, packed bitmasks consume `32` bytes/node vs `512` bytes/node for dense FP16 masks (exact **16x** compression) with `0` padded nodes.

## 2. Active-Ancestor MAC Reduction & Warp Hoisting
- **Theorem (`active_macs_under_10pct_of_dense`)**: For $N = 192$ and max depth $d \le 12$, active ancestor pairs are strictly $< 10\%$ of dense $N^2$, cutting tree-attention MACs by $> 10\times$.
- **Theorems (`warp_hoisting_reduces_kv_loads`, `dfs_reduces_warp_union`, `permutation_preserves_edges`)**: DFS pre-order permutation preserves exact edge count while grouping coherent subtrees into 32-thread warps so common ancestors (`AND` of warp bitmasks) are loaded once per warp rather than per thread.

## 3. Falsified Dead Ends
- **Theorem (`balanced_pad_wastes_over_80pct`)**: Padding an unbalanced 192-node EAGLE tree to a balanced $k$-ary tree wastes $> 80\%$ of slots (D2).
