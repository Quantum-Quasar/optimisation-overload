# Graveyard: Failed & Naive Approaches to Sequence Alignment

### 1. Naive Full `O(N M)` Needleman-Wunsch / Levenshtein DP Table (Catastrophic OOM)
- **Failure Mode:** Allocating the full `(N + 1) × (M + 1)` DP table (even in 4-byte `int32`) explodes quadratically with sequence length:
  - `N = M = 10,000`: `400 MB`
  - `N = M = 100,000`: **`40.0 GB` RAM** (instant OOM on standard workstations & GPUs)
  - `N = M = 1,000,000` (million-token diffing or bacterial genome alignment): **`4.0 TB` RAM**
- **Root Cause:** Storing every intermediate cell solely to reconstruct the traceback path, even though the optimal path itself has length only `O(N + M)` (`<= 2M` cells out of `N M`).
- **Resolution:** Hirschberg's divide-and-conquer algorithm computes only 2 rolling rows + 1 midpoint score vector (`3 × (min(N, M) + 1) × 4` bytes = **`1.2 MB` for `100k × 100k`**, a `> 33,000×` RAM reduction) while still producing the exact optimal alignment script.

### 2. Naive Forward-Only 2-Row Rolling DP (Loses the Traceback Path)
- **Failure Mode:** Replacing the `(N + 1) × (M + 1)` table with two rolling rows (`prev`, `curr`) computes the exact scalar edit distance `dp[N, M]` in `O(M)` memory, but overwrites all previous rows — making it impossible to reconstruct the alignment or diff script!
- **Root Cause:** Without saving backpointers or midpoint crossings, scalar score computation is one-way.
- **Resolution:** Combine a forward rolling pass on `A[:mid]` with a backward rolling pass on `reverse(A[mid:])` and `reverse(B)` to find the exact optimal crossing column `j* = argmin_j (fwd[j] + bwd[M - j])`, release the score buffers, and recurse on the two independent subproblems `(A[:mid], B[:j*])` and `(A[mid:], B[j*:])`.

### 3. Off-by-One Midpoint Reversal & Index Alignment Bugs
- **Failure Mode:** Two classic bugs break Hirschberg implementations silently on asymmetric or odd-length inputs:
  1. **Unreversed backward index:** Taking `argmin_j (fwd[j] + bwd[j])` instead of `argmin_j (fwd[j] + bwd[M - j])`. Because `bwd` was computed on `reverse(B)`, index `k` of `bwd` corresponds to the suffix `B[M - k:]` of length `k`, so the prefix `B[:j]` pairs with `bwd[M - j]`, NOT `bwd[j]`.
  2. **Leaking score buffers across recursion stack:** Retaining `fwd` and `bwd` in the parent stack frame while recursing into children inflates peak memory from `O(M)` to `O(M log N)`. Explicitly freeing `fwd` and `bwd` after computing `split_j` (and orienting the shorter string along the inner rolling buffer) guarantees strict `O(min(N, M))` peak RAM.
  3. **Infinite recursion on `N = 1`:** Splitting `mid = N // 2` when `N = 1` gives `mid = 0`, causing `(A[0:], B)` to recurse forever unless `N = 1` is handled directly as an `O(M)` base case.
