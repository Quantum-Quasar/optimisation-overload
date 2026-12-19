# Proofs: Radix-Tree Prefix Cache Hybrid LRU/LFU Eviction (`prefix-cache-radix-eviction-lfu`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. HBM Capacity & Prefix Contiguity Invariants
- **Theorems (`capacity_invariant_preserved`, `prefix_hit_reduces_prefill_tokens`, `full_prefix_hit_zero_recompute`, `prefill_flops_saved_monotone`)**: Evicting until `used + need <= cap + evicted` preserves strict HBM capacity bounds, while longer contiguous prefix hits monotonically cut uncached tokens and prefill FLOPs (reaching 0 at full hit).
- **Theorem (`swiss_cheese_hole_forces_suffix_recompute`)**: Proves why Dead End D3 (`Flat-Hash-Block-LRU-NoRadix`) fails — evicting an interior block at offset $k < h$ breaks prefix contiguity and forces recomputation of all $h - k$ downstream blocks.

## 2. Scan Resistance & Frequency Decay
- **Theorems (`scan_burst_evicts_hot_under_lru`, `scan_filter_protects_hot_tier`)**: Proves that any one-shot RAG scan exceeding `cap - H` pages evicts hot prefixes under pure LRU (D1), whereas a bounded probation/scan-bypass filter preserves all $H$ hot pages.
- **Theorems (`decay_strictly_shrinks_stale_freq`, `stale_lfu_blocks_active_session`, `ancestor_credit_monotone`)**: Proves why undecayed LFU (D2) suffers frequency fossilization when dead sessions have $f_{\text{stale}} > f_{\text{active}}$, how half-life decay strictly shrinks stale counts, and how ancestor hit propagation protects shared system/tool roots.
