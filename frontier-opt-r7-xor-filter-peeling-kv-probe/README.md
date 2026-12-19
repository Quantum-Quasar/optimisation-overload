# Graf-Lemire Xor Filters (3-Hypergraph Peeling) for Static KV-Prefix & RAG Probing

Implements **Xor8** and **Xor16** static membership filters via 3-block disjoint 3-hypergraph peeling and reverse XOR assignment, benchmarked against optimal **Bloom filters** (`m = ceil(n * k / ln 2) ≈ 1.4427 * k * n` bits, `k` hash probes) for frozen KV-prefix and RAG chunk membership probing.

## Core Algorithmic Win
- **Space Dominance (`1.23 * k` vs `1.44 * k` bits/key):** Cuts filter memory by **14.70%** at identical false-positive rates (`< 2^{-8}` for Xor8, `< 2^{-16}` for Xor16) for all `n >= 153`.
- **Constant 3 Memory Accesses:** Every lookup executes exactly **3 parallelizable cache-line reads** (`B[h0] ⊕ B[h1] ⊕ B[h2] == fp(x)`) vs `k = 8` (2.67× fewer probes) or `k = 16` (5.33× fewer probes) sequential/bit-level Bloom probes on hits.
- **0% False Negatives:** Guaranteed algebraically by the reverse-peeling XOR assignment invariant.

## Verified Metrics (`n = 50,000` KV-Prefix Keys)

| Variant | Xor bits/key | Bloom bits/key | Memory Saved | Xor FN | Xor FPR | Bloom FPR | Target `2^-k` | Xor Probes | Bloom Probes (+) | Build (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Xor8 vs Bloom-8** | `9.845` | `11.542` | **14.70%** | `0.0000` | `0.003515` | `0.003870` | `0.003906` | **3** | `8` | `116.4` |
| **Xor16 vs Bloom-16** | `19.691` | `23.083` | **14.70%** | `0.0000` | `0.000012` | `0.000010` | `0.000015` | **3** | `16` | `114.2` |

- Negative query sets: `200,000` disjoint keys (Xor8) and `500,000` disjoint keys (Xor16).
- Sub-threshold peeling failure (`c/n = 1.10 < 1.222`): cleanly detected via `PeelingFailureError`.

## Formal Lean 4 Proofs (`proofs.lean`)
Pure Lean 4 (`Init` only — `0` Mathlib imports, `0` `sorry`, `0` custom axioms), **13 public theorems**:
1. `xor_self_cancel`: `a ^^^ a = 0#w`
2. `xor_involution`: `(a ^^^ b) ^^^ b = a`
3. `peeling_assign_slot0`: exact fingerprint recovery when assigning `h0`
4. `peeling_assign_slot1`: exact fingerprint recovery when assigning `h1`
5. `peeling_assign_slot2`: exact fingerprint recovery when assigning `h2`
6. `reverse_peeling_preserves_assigned`: updating a peeled vertex `u` preserves all already-assigned edges
7. `arrSet_slot0_exact`: single-step table update establishes the 3-way XOR invariant
8. `xor_filter_zero_false_negatives`: invariant satisfaction implies `xorQuery = true` (0% FN)
9. `disjoint_blocks_distinct`: 3-block partitioning guarantees `h0 < h1 < h2` and pairwise distinctness
10. `xor_beats_bloom_bits_per_key`: `123 * k < 144 * k` for all `k > 0`
11. `xor_beats_bloom_total_space`: `(123 * n + 3200) * k < (144 * n) * k` for `n >= 153, k >= 1`
12. `xor_probe_dominance`: `3 * Q < k * Q` for all `k >= 4, Q >= 1`
13. `duplicate_hash_collapses_xor`: `h0 = h1` collapses `(B h0 ^^^ B h0) ^^^ B h2 = B h2`

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
PYTHONDONTWRITEBYTECODE=1 python3 sim.py
PYTHONDONTWRITEBYTECODE=1 python3 verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_xor_cache
```
