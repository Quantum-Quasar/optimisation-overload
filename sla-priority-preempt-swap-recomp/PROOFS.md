# Proofs: Optimal Swap-vs-Recompute Preemption Policy (`sla-priority-preempt-swap-recomp`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Per-Request & Mixed-Workload Crossover Optimality
- **Theorems (`crossover_le_swap`, `crossover_le_recomp`, `hybrid_strictly_beats_both_static`)**: Selecting $\min(T_{\text{swap}}(L), T_{\text{recomp}}(L, L_{\text{hit}}))$ per request never exceeds either static policy, and strictly dominates both `Always-Swap` (D1) and `Always-Recompute` (D2) on mixed workloads containing both short/high-prefix and long/low-prefix sequences.

## 2. Prefix-Hit Dominance & Async DMA Overlap
- **Theorems (`higher_prefix_hit_reduces_uncached`, `full_prefix_hit_zero_uncached`, `async_dma_reduces_swap`)**: Higher prefix-cache hit length strictly shrinks uncached recompute length (reaching 0 at full hit), while overlapping PCIe swap-in with decode strictly cuts effective swap latency.

## 3. SLA Priority Preservation & HBM Conservation
- **Theorems (`hbm_deficit_satisfied`, `p2_eviction_beats_p0_sla`, `zero_p0_evictions_when_low_covers`, `quadratic_recomp_scales_4x`)**: Priority-tiered victim selection guarantees `0` P0 interactive evictions whenever lower-priority pages cover the HBM deficit, while quadratic prefill blowup (`4x` per `2x` context length) explains why `Always-Recompute` (D2) collapses on long contexts.
