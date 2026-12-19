# Graveyard — Quantitative Failure Modes & Rejected Variants

### 1. Sub-Threshold Load Factor (`c / n < 1.222`) — Non-Empty 2-Core Peeling Failure
- **Hypothesis:** Pack the 3-hypergraph tighter at `c / n = 1.10` (`8.80` bits/key for Xor8) to beat `1.23 * k` by another 10%.
- **Observed Failure:** The 3-uniform random hypergraph peeling threshold is `c* ≈ 1.2218`. At `c / n = 1.10` (`n = 5,000`, `additive_margin = 0`), a giant 2-core remains where every vertex has degree `>= 2`; the peeling queue exhausts early and raises `PeelingFailureError` across 100% of hash seeds.
- **Exact `breaks_at`:** `c / n < 1.222` asymptotically (and small-`n` variance requires the `+32` additive margin so `c = floor(1.23 * n) + 32` peels in `<= 1–2` seeds).

### 2. Unpartitioned Global Hashing (`h0, h1, h2 ∈ [0, c)`) — Self-Cancellation Bug
- **Hypothesis:** Map all three hashes uniformly over `[0, c)` instead of three disjoint blocks `[0, B), [B, 2B), [2B, 3B)` to simplify arithmetic.
- **Observed Failure:** For any key where `h0(x) = h1(x)`, XOR self-cancellation collapses `B[h0] ⊕ B[h1] ⊕ B[h2] = B[h2]` (formally proven in `proofs.lean::duplicate_hash_collapses_xor`), corrupting degree counts in the XOR-trick peeling table (`t2idx[v] ^= i` cancels `i` twice!) and breaking the zero-false-negative invariant.
- **Exact `breaks_at`:** Collision probability `~ 3 / c` per key; for `n = 50,000` (`c ≈ 61,533`), `~2.4` keys per build suffer self-loops, causing immediate construction failure or silent false negatives.

### 3. Dynamic Post-Build Insertions on Frozen Xor Tables
- **Hypothesis:** Support online insertion of new KV-prefix keys by mutating `B[h0(x_new)] = fp(x_new) ⊕ B[h1(x_new)] ⊕ B[h2(x_new)]` in-place.
- **Observed Failure:** Unlike Bloom filters (monotone OR-only bits), flipping bits in `B[h0(x_new)]` invalidates every previously stored key sharing slot `h0(x_new)` (average vertex degree `3n / c ≈ 2.44`), immediately introducing `~1.44` false negatives per mutated key.
- **Exact `breaks_at`:** `1` dynamic insertion into a populated slot breaks the zero-FN invariant. Xor filters are strictly for immutable/frozen KV-prefix snapshots and static RAG shard indexes (rebuilt in `~115 ms` per 50K keys).

### 4. Tiny Keysets (`n < 153`) with Additive Peeling Margin (`+32`)
- **Hypothesis:** Xor filters always beat Bloom filters in total memory regardless of set size `n`.
- **Observed Failure:** Because the `+32` additive peeling margin costs `32 * k` bits, `(1.23 * n + 32) * k >= 1.44 * n * k` whenever `n <= 152` (exact crossover proven in `proofs.lean::xor_beats_bloom_total_space`).
- **Exact `breaks_at`:** `n <= 152` keys; above `n >= 153`, Xor filters strictly dominate Bloom filters in total memory for all `k >= 1`.
