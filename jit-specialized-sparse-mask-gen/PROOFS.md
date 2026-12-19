# Formal Proofs: Runtime JIT-Specialized Block-Sparse Attention Mask Compilation

All 10 theorems (plus helper lemma `mul_pred_even`) are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## Theorem Summary

1. **`causal_tile_partition_exact`**: Exact tri-state partition $\mathrm{EMPTY}(T) + \mathrm{FULL}(T) + \mathrm{PARTIAL}(T) = T^2$ for every grid size $T \in \mathbb{N}$.
2. **`causal_16k_empty_tiles_exact`**: For $N=16384, B=64$ ($T=256$), causal JIT skips exactly $32{,}640$ `EMPTY` tiles and executes $32{,}640$ branchless `FULL` + $256$ `PARTIAL` tiles.
3. **`homogeneous_full_queue_zero_divergence`**: Routing `FULL` tiles into a dedicated homogeneous warp queue incurs $0$ divergent warps.
4. **`causal_active_strictly_lt_dense`**: Active tiles are strictly fewer than dense $T^2$ for all $T \ge 2$.
5. **`doc_packed_block_diag_strict_savings`**: Packing two documents of tile lengths $a, b > 0$ strictly reduces active area ($a^2 + b^2 < (a+b)^2$).
6. **`causal_rle_runs_le_csr_entries`**: Causal RLE stores at most $T - 1$ `FULL` runs vs $T(T-1)/2$ block-CSR entries for all $T \ge 2$.
7. **`causal_16k_rle_128x_compression`**: At $T=256$, RLE stores $255$ runs vs $32{,}640$ CSR `FULL` tiles ($128\times$ run-count compression).
8. **`dense_mask_16k_bytes`**: Materializing a dense $N \times N$ byte mask at $N=16384$ requires $268{,}435{,}456$ bytes (`256 MiB`, Dead End D3).
9. **`sliding_window_row_bound`**: Sliding-window + sink attention touches at most $T(W + S + 1) \le T^2$ tiles.
10. **`skip_empty_strictly_reduces_tiles`**: Skipping any `EMPTY` tile strictly reduces executed tile count.

## Verification
```bash
/usr/bin/lean jit-specialized-sparse-mask-gen/proofs.lean
```
