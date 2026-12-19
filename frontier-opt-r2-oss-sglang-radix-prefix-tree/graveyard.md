# Graveyard: Rejected & Failed Prefix-Caching Designs

All failure modes below are deterministically reproduced by `sim.py` and `verify.py`.

---

## 1. `NoCache-FCFS` (Stateless Full-Prefill Baseline)
- **Design:** Discard KV states after each request finishes; recompute full causal prefill $O(L^2)$ on every turn, query, or ToT branch.
- **Failure Mode:** Recomputes shared 1,024–1,536-token system/few-shot/root prefixes on every single request (`0.0%` hit rate).
- **Quantitative Breakdown (`sim.py`):**
  - `multi_turn_agent`: `48,960` prefill tokens, `333,131.1 GFLOPs` (**`5.06×` more FLOPs** than `Radix-LPF`).
  - `few_shot_batch`: `65,280` prefill tokens, `448,491.2 GFLOPs` (**`6.41×` more FLOPs** than `Radix-LPF`).
  - `tree_of_thought`: `67,584` prefill tokens, `460,351.8 GFLOPs` (**`5.34×` more FLOPs** than `Radix-LPF`).

## 2. `Radix-FCFS` (Radix Cache Paired with Arrival-Order FCFS Under Tight KV Capacity)
- **Design:** Use SGLang's compressed `RadixCache` with LRU leaf eviction, but schedule requests in strict arrival order (FCFS) when concurrent sessions/templates exceed KV capacity.
- **Failure Mode:** Cyclic LRU thrashing! Interleaved requests from `6` sessions or `4` few-shot templates evict template `0` right before template `0`'s next query is scheduled.
- **Quantitative Breakdown (`sim.py`):**
  - `multi_turn_agent`: **`0.0%` prefix hit rate**, `44,160` tokens thrash-evicted (`12.7×` more evictions than `Radix-LPF`'s `3,488`).
  - `few_shot_batch`: **`0.0%` prefix hit rate**, `62,016` tokens thrash-evicted (`8.3×` more evictions than `Radix-LPF`'s `7,488`).
  - `tree_of_thought`: Reuses root prefix (`68.2%` hit, `3.05×` FLOP reduction) but thrashes intermediate 256-token branches (`16,512` evicted vs `8,192` under `Radix-LPF`, leaving **`1.75×`** FLOP reduction on the table).

## 3. `Uncompressed-Token-Trie` (1 Node Per Token Without Edge Compression)
- **Design:** Store one trie node per token instead of compressed `(key, kv_indices)` edge segments with `_split_node`.
- **Failure Mode:** For a `6,200`-token KV pool, creates `6,200` Python/C++ heap objects and `O(L)` pointer-chasing hops per lookup/lock/evict vs `O(depth)` compressed edges (`4–15` splits across `40–48` requests in `sim.py`), inflating CPU scheduler latency by `>100×` on long contexts.

## 4. `Unlock-Free-LRU-Eviction` (Evicting Without `lock_ref` Protection)
- **Design:** Allow LRU eviction to reclaim any leaf node without path-to-root `inc_lock_ref` / `dec_lock_ref` protection during active prefill/decode or during `insert()`'s own eviction pass.
- **Failure Mode:** Corrupts in-flight KV pointers or deletes the insertion ancestor node mid-`insert()` (`lock_ref_eviction_safety` in `proofs.lean`), causing silent attention corruption or dangling KV pool indices.
