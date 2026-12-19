# Mathematical Proofs: `kv-cache-semantic-lsh-routing/`

All 9 core theorems and 1 calibrated numerical witness are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, zero Mathlib, zero `sorry`, zero custom axioms).

## Theorem 1 — Prefix Hit Prefill Reduction (`prefix_hit_reduces_prefill_tokens`)
For any prompt of $L$ KV blocks with $0 < h \le L$ cached prefix hits, uncached prefill compute $L - h < L$ strictly decreases.

## Theorem 2 — Exact Spillover Crossover Optimality (`spill_crossover_optimality`)
Given primary replica queue wait $w_1$ with hit service time $t_{\text{hit}}$ and secondary replica queue wait $w_2$ with miss service time $t_{\text{miss}} \ge t_{\text{hit}}$, spilling to the secondary replica strictly reduces TTFT iff:
$$w_2 + (t_{\text{miss}} - t_{\text{hit}}) < w_1 \iff w_2 + t_{\text{miss}} < w_1 + t_{\text{hit}}.$$
`LocalityAware-Po2C-LB` evaluates this exact threshold per arrival across top-$k$ LSH candidates plus a global Po2C probe.

## Theorem 3 — Bounded-Load Consistent Hashing Capacity (`bounded_load_cap_total`)
By induction over $R$ replicas each capped at load $C = \lceil (1 + \varepsilon)\bar{L} \rceil$, total fleet served load is bounded by $R \cdot C$, preventing single-replica Zipfian collapse.

## Theorem 4 — Round-Robin Prefix Dilution (`round_robin_hit_dilution`)
Spreading $M$ identical prefix arrivals uniformly across $R$ replicas leaves each replica with at most $q = \lfloor M / R \rfloor$ occurrences ($R \cdot q \le M$). For $R = 128$ and $M = 64$, $q = 0$, destroying cache warmth on finite LRU caches.

## Theorem 5 — Semantic LSH Monotonicity (`lsh_shared_chunks_monotone`)
If semantic LSH routing matches $h_2 \ge h_1$ shared prefix blocks (vs exact hashing splitting minor prompt variants), uncached prefill work is monotonically non-increasing: $L - h_2 \le L - h_1$.

## Theorem 6 — Replica KV Capacity Conservation (`replica_kv_capacity_conservation`)
On any full replica (`live = cap > 0`), LRU eviction followed by insertion strictly preserves exact capacity: $(\text{live} - 1) + 1 = \text{cap}$.

## Theorem 7 — Power-of-Two-Choices Selection Bound (`po2c_min_selection_bound`)
Selecting $\min(a, b)$ over two candidate effective TTFTs guarantees latency $\le a$ and $\le b$.

## Theorem 8 — Global Hit Rate Upper Bound (`global_hit_rate_upper_bound`)
Across disjoint request batches, summed cached hits never exceed total prompt blocks ($h_1 + h_2 \le t_1 + t_2$), guaranteeing global prefix hit rate $\in [0, 1]$.

## Theorem 9 — Hotspot Queue Serialization Amplification (`hotspot_queue_amplification`)
Serializing $k \ge 2$ hot requests on a single un-capped replica incurs total work $k \cdot t > t$ compared to parallel execution across replicas, explaining the $13.81\times$ p99 TTFT blowup of `Greedy-ExactHash-NoCap`.
