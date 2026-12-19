# Optimization Graveyard — Knuth–Yao Quadrangle Inequality DP

This graveyard documents failed, suboptimal, or unsound approaches to interval dynamic programming and the exact failure modes they trigger.

## 1. Naive $O(N^3)$ Full-Range Split Search
- **Approach:** For every interval $[i, j)$ of length $\ell = j - i$, scan every split point $k \in (i, j)$ (or root $r \in [i, j)$ for OBST).
- **Why it fails at scale:** Performs $\sum_{\ell=2}^N (N - \ell + 1)(\ell - 1) = \frac{N^3 - N}{6}$ inner-loop comparisons. At $N = 400$, this requires **10.75 million** comparisons (~0.88s in pure Python), whereas Knuth–Yao collapses the exact same DP to **160,150** comparisons (**67.10x fewer operations**, **36.47x faster wall-clock**) with zero numerical approximation (`diff == 0`).
- **Root cause:** Ignores the structural monotonicity of optimal split points induced by the Quadrangle Inequality (`opt[i][j-1] <= opt[i][j] <= opt[i+1][j]`), re-scanning splits that are provably dominated.

## 2. Blindly Applying Knuth–Yao Without the Quadrangle Inequality (Matrix Chain Multiplication)
- **Approach:** Restricting the inner split loop to `[opt[i][j-1], opt[i+1][j]]` on Matrix Chain Multiplication (MCM), whose transition is `dp[i][j] = min_k (dp[i][k] + dp[k][j] + p_i * p_k * p_j)`.
- **Why it fails catastrophically:** MCM's cost depends on the split dimension $p_k$ and violates the Quadrangle Inequality (formally proved in `proofs.lean`, Theorem 14: for $p = [10, 1, 10, 1]$, $w(0,2)+w(1,3) = 101 > 20 = w(0,3)+w(1,2)$).
- **Verified counterexample (`sim.py`, `test_knuth_yao_dp.py`):** On just 6 matrices with dimensions `dims = [42, 32, 26, 14, 16, 3, 4]`:
  - Exact optimal MCM cost: **8,796**
  - Blind Knuth–Yao cost: **33,404** (**+24,608 error — 3.80x worse than optimal**)
  - Optimal split monotonicity violations: **2**
- **Lesson:** Never apply Knuth–Yao unless $w(i, j)$ is independent of $k$ and satisfies both the Quadrangle Inequality $w(a,c)+w(b,d) \le w(a,d)+w(b,c)$ and interval containment monotonicity $w(b,c) \le w(a,d)$ (for MCM, use Hu–Shing's $O(N \log N)$ polygon-triangulation algorithm instead).

## 3. Off-by-One Boundary & Base-Case Indexing Bugs
- **Bug A — Exclusive upper bound `range(lo, hi)`:** Python's `range(lo, hi)` omits `hi = opt[i+1][j]`. Because `opt[i][j]` frequently equals `opt[i+1][j]` on skewed weights, dropping `hi` silently produces suboptimal costs and breaks monotonicity on the next diagonal. Must always be inclusive: `range(lo, hi + 1)`.
- **Bug B — Uninitialized base diagonal `opt`:**
  - For OBST (`dp[i][i+1] = freq[i]`), the base optimal root is `opt[i][i+1] = i` (length 1).
  - For Chunk-Merge (`dp[i][i+1] = 0`, `dp[i][i+2] = w(i, i+2)`), length-1 intervals have no split point; the base optimal split is `opt[i][i+2] = i + 1` (length 2), and Knuth–Yao starts at `length = 3`. Leaving `opt[i][i+2] = 0` collapses all lower bounds to `0`, silently reverting to $O(N^3)$ or reading out-of-bounds splits.
- **Bug C — Inconsistent tie-breaking:** When multiple split points achieve the exact same minimum cost, mixing `<` and `<=` inconsistently across cells can pick a non-monotone representative split even when a monotone optimal split exists. Strict `<` (always selecting the leftmost optimal split) guarantees canonical monotonicity `opt[i][j-1] <= opt[i][j] <= opt[i+1][j]`.
