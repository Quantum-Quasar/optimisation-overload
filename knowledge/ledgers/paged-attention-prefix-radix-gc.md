# Ledger: Lock-Free Radix-Tree KV Prefix Cache GC & Slab Compaction
- **Directory:** `paged-attention-prefix-radix-gc/`
- **Audit Section(s):** `Sec 4.5 / Sec 6.4`
- **Verification Contract:** `python3 paged-attention-prefix-radix-gc/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `LockFree-Epoch-RadixGC` | `[PROMISING]` | `0.00 ms` STW pause (vs `6.66 ms`), `0` UAF violations, `70.2%` prefix hit rate, `3.36x` prefill compute reduction (`2,094` vs `7,035` blocks) | Yes (exact refcount + EBR safety) | Atomic `refcount` + EBR grace periods decouple reclamation from active readers |
| `BoundedFrag-Slab-Compactor` | `[PROMISING]` | `16.49x` lower external fragmentation (`49.48% -> 3.00%`), reclaims `23/48` physical slabs (`25` vs `48` used) with only `187` CoW copies | Yes (exact block conservation) | Incremental evacuation of slabs with occupancy `< alpha=0.75` bounds wasted slots |
| `STW-GlobalLock-RadixGC` | `[NOT PROMISING]` | `6.66 ms` max stop-the-world GC pause blocking all concurrent threads | Yes | Global mutex tree sweep scales linearly $O(N)$ with radix node count |
| `Naive-LRU-NoCompaction` | `[NOT PROMISING]` | `49.48%` external fragmentation, `48/48` slabs pinned (`0` slabs reclaimable) | Yes | Scattered multi-tenant evictions leave half-empty slabs across entire HBM pool |
| `EagerFree-NoPrefixCache` | `[NOT PROMISING]` | `0.0%` prefix hit rate, `3.36x` higher prefill compute (`7,035` vs `2,094` blocks) | Yes | Freeing blocks immediately at `refcount == 0` forfeits all cross-turn/tenant reuse |

## Reusable Verified Primitives (For Other Problems)
- **Lock-Free Atomic Refcount + EBR Grace-Period Reclaimer (`PagedRadixPrefixCacheSim`, Lean: `refcount_safety_no_uaf`, `ebr_grace_period_safety`, `radix_block_conservation`)**: Reusable zero-pause memory reclamation protocol for concurrent KV prefix trees and speculative verification trees.
- **Fragmentation-Bounded Incremental Slab Compactor (`_compact_sparse_slabs`, Lean: `slab_evacuation_conserves_live_blocks`, `compacted_slab_fragmentation_bound`)**: Guarantees $F_{\text{ext}} \le (1 - \alpha) + \alpha / (S + 1)$ via atomic CoW pointer swaps.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `STW-GlobalLock-RadixGC` — Acquiring a global mutex over the radix prefix tree to mark-and-sweep unreferenced leaves.
  - **`breaks_at`:** Tree sizes $\ge 1{,}000$ nodes under concurrent serving (`6.66 ms` STW pause at ~1,480 nodes, exceeding single-token decode latency on H100/B200).
  - **`salvage`:** Bottom-up leaf eviction ordering (evicting parent only after all children are evicted) is preserved in `LockFree-Epoch-RadixGC`.
  - **`closeness`:** Acceptable only for tiny single-tenant trees ($< 100$ nodes) with strict offline batching.
- **`kind`:** `known_barrier`
  - **`strategy`:** `Naive-LRU-NoCompaction` — Evicting individual KV blocks in LRU order without physical slab compaction.
  - **`breaks_at`:** Multi-tenant prefix churn across $\ge 16$ slabs (`49.48%` external fragmentation, `48/48` slabs pinned with zero empty slabs returnable).
  - **`salvage`:** LRU ordering of `refcount == 0` leaves is directly reused as the eviction victim selector before slab compaction.
  - **`closeness`:** Sufficient only when physical memory is never shared across pools/tenants or allocated in contiguous multi-block slabs.
- **`kind`:** `regime_inversion`
  - **`strategy`:** `EagerFree-NoPrefixCache` — Immediately freeing KV blocks as soon as `refcount` drops to `0`.
  - **`breaks_at`:** Any workload with $> 20\%$ shared system/RAG/agentic prefixes (`0.0%` hit rate vs `70.2%`, `3.36x` higher prefill compute).
  - **`salvage`:** Reference-count decrement path is reused; simply deferring free into an evictable LRU queue recovers full prefix reuse.
  - **`closeness`:** Competitive only for completely disjoint, zero-shared-prefix single-turn requests.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `BoundedFrag-Slab-Compactor` to asynchronous DMA-engine slab migration overlapped with decode attention kernels.
- [ ] Compose `LockFree-Epoch-RadixGC` with CXL3 / host-DRAM tiering so evicted slabs demote to host memory before reclamation.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.5 / 6.4:** `[Empirical Note — Promising]` Lock-free EBR radix-tree prefix GC paired with incremental $\alpha=0.75$ slab compaction (`paged-attention-prefix-radix-gc/`) eliminates STW pauses (`6.66 -> 0.00 ms`), guarantees `0` UAF violations, achieves `70.2%` prefix hit rate (`3.36x` prefill compute reduction), and cuts external slab fragmentation `16.49x` (`49.48% -> 3.00%`).
- **Section 4.5:** `[Empirical Note — Not Promising / Falsified]` Global-lock STW radix GC (`6.66 ms` stalls), uncompacted paged LRU (`49.48%` external fragmentation), and eager-free without prefix caching (`3.36x` prefill overhead) are falsified.
