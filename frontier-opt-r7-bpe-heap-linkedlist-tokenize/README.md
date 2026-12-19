# O(N log N) Priority-Queue + Doubly-Linked-List BPE Tokenization (`frontier-opt-r7-bpe-heap-linkedlist-tokenize`)

Pure fundamental algorithmic optimization eliminating the $O(N^2)$ repeated full-string rescan of naive BPE encoding down to $O(N \log N)$ via a doubly-linked list (`prev[]`, `nxt[]`, `alive[]`) paired with a binary min-heap keyed by `(rank, left_idx, right_idx)` and exact rank-guarded lazy stale deletion — preserving **100% bit-exact token-ID parity**.

---

## Verified Headline Metrics (`sim.py`, 256-merge byte-level BPE)

| $N$ (bytes) | Out Tokens | Merges | Parity | Naive Rescan Ops | Heap+DLL Ops | Op Collapse | Naive CPU | Heap+DLL CPU | Wall Speedup |
|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| 100 | 20 | 80 | EXACT | `4,779` | `172` | `27.8x` | `0.3 ms` | `0.08 ms` | `4.5x` |
| 500 | 75 | 425 | EXACT | `122,049` | `978` | `124.8x` | `9.1 ms` | `0.34 ms` | `26.7x` |
| 1,000 | 146 | 854 | EXACT | `489,060` | `1,964` | `249.0x` | `33.0 ms` | `0.69 ms` | `48.0x` |
| 2,000 | 291 | 1,709 | EXACT | `1,957,095` | `3,930` | `498.0x` | `132.7 ms` | `1.32 ms` | **`100.5x`** |
| 4,000 | 585 | 3,415 | EXACT | `7,827,764` | `7,854` | `996.7x` | `532.0 ms` | `4.08 ms` | **`130.5x`** |
| 10,000 | 1,457 | 8,543 | EXACT | `48,935,760` | `19,644` | `2,491.1x` | (analyt) | `8.36 ms` | N/A |
| 20,000 | 2,911 | 17,089 | EXACT | `195,757,405` | `39,294` | **`4,981.9x`** | (analyt) | **`22.68 ms`** | N/A |

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Pure Lean 4 `Init` only (**ZERO `Mathlib`**, **ZERO `sorry`**, **ZERO custom axioms**) — **14 public theorems**:

1. `merge_step_decreases_length` — Every merge strictly decreases sequence length (`len - 1 < len`).
2. `bpe_total_merges_le_n_minus_1` — Total merges performed on length-$N$ input is strictly $\le N - 1$.
3. `bpe_termination_measure_strict` — Strict decrease of termination measure guaranteeing halt in $\le N - 1$ steps.
4. `merge_preserves_unrelated_symbols` — Merging `(i, j)` leaves `sym[u]` unchanged for all $u \neq i$.
5. `merge_preserves_unrelated_alive` — Merging `(i, j)` leaves `alive[u]` unchanged for all $u \neq j$.
6. `merge_preserves_unrelated_next` — Merging `(i, j)` leaves `nxt[u]` unchanged for all $u \neq i$.
7. `merge_preserves_unrelated_prev` — Merging `(i, j)` leaves `prev[u]` unchanged for all $u \neq \text{nxt}(j)$.
8. `local_adjacency_pair_invariance` — Every active pair `(u, v)` disjoint from `{i, j}` remains 100% invariant (liveness, adjacency, and symbols), proving only `O(1)` local heap updates are needed.
9. `total_heap_pushes_le_3n` — Total heap pushes (and therefore total pops including lazy deletions) $\le 3(N - 1) \le 3 N$.
10. `naive_bpe_quadratic_scan_sum` — Exact quadratic scan identity $2 \cdot \sum_{k=1}^{N} k = N(N + 1)$.
11. `exp_beats_3k` — $3 k < 2^k$ for all $k \ge 4$.
12. `heap_bpe_strictly_beats_naive_log2` — $3 N \log_2 N < N^2$ for all $N \ge 16$.
13. `heap_ops_lt_naive_triangular_scans` — $3 N \log_2 N < N(N - 1)/2$ for all $N \ge 64$.
14. `concrete_20k_speedup_bound` — At $N = 20{,}000$, $\lfloor \frac{N(N-1)/2}{3 N \log_2 N} \rfloor = 238$.

---

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
