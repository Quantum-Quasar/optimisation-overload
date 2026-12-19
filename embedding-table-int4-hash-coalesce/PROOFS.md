# Mathematical Proofs: Warp-Coalesced INT4 Embedding Lookup & Frequency-Sorted Hot-Row Caching

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Exact INT4 Nibble Packing & 4x Payload Compression
For an even embedding dimension $d = 2k$, packing two unsigned 4-bit nibbles $\text{lo}, \text{hi} \in [0, 15]$ as $b = \text{lo} + 16\cdot\text{hi}$ satisfies exact lossless round-trip extraction (`nibble_unpack_lo_exact`, `nibble_unpack_hi_exact`):
$$b \bmod 16 = \text{lo}, \qquad \lfloor b / 16 \rfloor = \text{hi}.$$
The packed payload is $k$ bytes vs. $4k$ bytes for FP16 (`int4_payload_exact_4x_smaller`), and even with 4-byte per-row FP16 scale/zero-point metadata, `k + 4 < 4k` for all $d \ge 4$ (`int4_with_meta_strictly_less_fp16`).

## 2. Warp Coalescing & Cache-Line Sector Efficiency
Assigning an entire 32-thread warp to load one 128-byte-aligned row eliminates cache-line sector waste (`warp_coalesced_zero_sector_waste`). By contrast, assigning 1 thread per random lookup ID triggers up to 32 separate 128-byte HBM sector transactions per warp (`uncoalesced_warp_32x_amplification`).

## 3. Frequency-Sorted Hot-Row L2 Pinning
Partitioning remapped IDs into a disjoint L2-pinned FP16 hot slab $[0, K_{\text{hot}})$ and a warp-coalesced INT4 cold tail $[K_{\text{hot}}, N)$ (`hot_slab_disjoint_from_cold_tail`) bounds total memory below FP16 (`hybrid_table_footprint_le_fp16`) while cutting both HBM cold misses (`hot_cache_reduces_hbm_lookups`) and frequency-weighted quantization error (`hybrid_weighted_error_strictly_less`) strictly by the Zipfian hit fraction $h / Q$.
