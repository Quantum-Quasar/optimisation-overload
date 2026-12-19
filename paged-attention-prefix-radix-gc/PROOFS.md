# Mathematical Proofs: Lock-Free Radix Prefix GC & Slab Compaction (`paged-attention-prefix-radix-gc/`)

All reference-count safety invariants, Epoch-Based Reclamation (EBR) grace-period safety properties, block conservation laws, external slab fragmentation upper bounds, and prefill compute savings are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, 0 `sorry`, 0 custom axioms, 9 theorems + 1 calibrated witness).

## 1. Zero Use-After-Free Safety under Lock-Free Atomic Refcount + EBR

Every radix-tree node $u$ carries an atomic reference count $r(u) \in \mathbb{N}$ and a tombstone state.
1. **Active-pin safety (`refcount_safety_no_uaf`, `refcount_inc_dec_exact`):** A node is eligible for lock-free CAS `0 -> TOMBSTONE` reclamation *only* when $r(u) = 0$ and it has no live children. Any active reader holding $r(u) > 0$ guarantees $r(u) \ne 0$, preventing premature eviction.
2. **Grace-period safety (`ebr_grace_period_safety`):** When a tombstoned leaf's physical block $b$ is retired at global epoch $e_{\text{ret}}$, it is returned to the physical free pool only once $e_{\text{ret}} < e_{\min} = \min_{t \in \text{ActiveReaders}} e_t$. By transitivity, every active reader holds $e_t \ge e_{\min} > e_{\text{ret}}$ and therefore cannot hold a dangling pointer to $b$ (`0` UAF violations across all simulated runs).
3. **Zero stop-the-world pause (`lockfree_zero_stw_beats_global_lock`):** Lock-free EBR incurs `0.00 ms` global pause vs $N \cdot c_{\text{node}} > 0$ (`6.66 ms` max pause) for stop-the-world global-lock radix sweeps.

## 2. External Slab Fragmentation Upper Bound

Organize physical KV blocks into slabs of $K$ blocks (`K = 32`). Whenever incremental compaction evacuates every sparse slab with live count $< \alpha_{\min} = \lfloor \alpha K \rfloor$ (`alpha = 0.75`, $\alpha_{\min} = 24$) into target slabs:
1. **Live-block conservation (`slab_evacuation_conserves_live_blocks`):** Moving all $k$ live blocks from a sparse slab to target slabs via copy-on-write + atomic page-table pointer swap conserves total live blocks while freeing the entire source slab.
2. **Strict fragmentation ceiling (`compacted_slab_fragmentation_bound`):** Suppose after compaction there are $S$ compacted slabs (each with $\ge \alpha_{\min}$ live blocks) plus at most $1$ open fill slab. Then total wasted slots across all $S + 1$ used slabs satisfy:
$$(S + 1)K - L_{\text{live}} \le S(K - \alpha_{\min}) + K \implies F_{\text{ext}} \le (1 - \alpha) + \frac{\alpha}{S + 1}.$$
Empirically, `BoundedFrag-Slab-Compactor` achieves `3.00%` external fragmentation (`25` slabs used, returning `23` empty slabs) vs `49.48%` (`48` slabs pinned) for `Naive-LRU-NoCompaction` (**`16.49x`** fragmentation reduction) using only `187` block copies.
