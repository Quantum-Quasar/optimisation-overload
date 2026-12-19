# Graveyard: Rejected & Buggy BPE Tokenization Designs

All failure modes below are quantitatively reproduced by `sim.py` and asserted in `test_bpe_heap.py` / `verify.py`.

---

## 1. `[NOT PROMISING]` Lazy Heap Deletion Without Symbol-Rank Guard (`bpe_encode_buggy_no_rank_guard`)
- **Idea:** Check only `alive[i] and alive[j] and nxt[i] == j` when popping `(rank, i, j)` from the min-heap, assuming a stale entry can only occur if one endpoint was deleted or unlinked.
- **Exact Failure Mode (`breaks_at`):**
  When node `j` is the left endpoint of an earlier merge `(j, k) -> w`, `sym[j]` mutates in-place while `alive[i]`, `alive[j]`, and `nxt[i] == j` ALL remain `True`! On `b"abcd"` with ranks `(b,c)=0, (a,b)=1, (bc,d)=2, (a,bc)=5`, the stale entry `(rank=1, 0, 1)` fires prematurely at rank `1` instead of rank `5`, producing **`[ABC, D]` instead of exact `[A, BCD]`** — silent token-ID corruption.
- **Fix:** Always validate `merge_ranks.get((sym[i], sym[j])) == rank` (O(1) dict lookup) before merging.

---

## 2. `[NOT PROMISING]` Missing Left-to-Right Tie-Breaking (`bpe_encode_buggy_right_tiebreak`)
- **Idea:** Key the min-heap only by `(rank, ...)` without ordering equal-rank pairs by ascending left index `i`.
- **Exact Failure Mode (`breaks_at`):**
  On any odd-length run of identical bytes such as `b"aaa"` with `(a, a) -> aa`, popping the right pair first yields **`[a, aa]`** instead of standard left-to-right **`[aa, a]`**, breaking 100% parity with GPT-2 / tiktoken / SentencePiece BPE.
- **Fix:** Key heap tuples by `(rank, left_idx, right_idx)` so equal-rank merges strictly resolve leftmost-first.

---

## 3. `[NOT PROMISING]` Classic Naive Full-String Rescan (`bpe_encode_naive_rescan`)
- **Idea:** Rescan the entire remaining token list from index `0` to `len - 2` after every merge to avoid doubly-linked-list bookkeeping.
- **Exact Failure Mode (`breaks_at`):**
  Pair inspections grow as $\frac{1}{2} N^2$: `7,827,764` ops (`532.0 ms`, **`130.5x` slower**) at $N = 4{,}000$, and **`195,757,405` ops (`4,981.9x` more ops)** at $N = 20{,}000$ (~13 seconds in Python vs `22.68 ms` for Heap+DLL).
- **Fix:** Maintain `prev[]` / `nxt[]` arrays and push only the `O(1)` newly adjacent pairs `(prev[i], i)` and `(i, nxt[j])` after each merge.

---

## 4. `[NOT PROMISING]` Eager Heap Deletion (`heap.remove` + `heapify`)
- **Idea:** Eagerly delete invalidated neighbor entries `(prev[i], i)` and `(j, nxt[j])` from the binary heap on every merge instead of using lazy deletion.
- **Exact Failure Mode (`breaks_at`):**
  Searching an arbitrary element in a binary heap is $O(N)$, turning each of the $O(N)$ merges back into $O(N)$ work — destroying the $O(N \log N)$ bound and regressing to $O(N^2)$!
- **Fix:** Leave stale entries in the heap and discard them in $O(1)$ upon pop; Theorem 9 proves total pushes (and thus total pops including all stale entries) are strictly bounded by $\le 3(N - 1)$.
