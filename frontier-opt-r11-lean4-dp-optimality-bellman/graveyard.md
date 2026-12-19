# Graveyard: Rejected DP & Shortest-Path Heuristics

This file documents three classic algorithmic failures caught by our Bellman dual-potential auditor, memoization tracker, and optimal-substructure checks.

## 1. `[NOT PROMISING]` Dijkstra's Algorithm on Signed (Negative-Edge) Graphs
- **Idea:** Run standard greedy-settling Dijkstra (`O(E log V)`) on graphs containing negative edge weights (e.g., arbitrage/reward-shaping DAGs) to avoid Bellman-Ford's `O(V * E)` cost.
- **Exact Failure Mode:** On the 5-vertex graph `[(0,1,5), (0,2,2), (1,3,-10), (2,3,2), (3,4,1)]`, Dijkstra permanently settles `v = 3` at `dist = 4` and `v = 4` at `dist = 5` before popping `v = 1` (`dist = 5`), which subsequently lowers `dist[3]` to `-5`. Vertex `4` is never re-relaxed, leaving `dist[4] = 5.0` instead of the true shortest path `-4.0` (`bellman_ford_neg_edge_dist_v4 = -4.0`). The Bellman dual-potential auditor immediately rejects Dijkstra (`dijkstra_neg_edge_certified = False`), while Bellman-Ford passes with `0` violations (`bellman_ford_neg_edge_certified = True`).
- **Breaks At:** Any graph with negative edge weights where a settled vertex has an incoming negative edge from an unsettled vertex.

## 2. `[NOT PROMISING]` Unmemoized Overlapping-Subproblem Recursion
- **Idea:** Evaluate Bellman recurrences top-down via direct recursion without a memoization table.
- **Exact Failure Mode:** Overlapping subproblems re-evaluate exponentially (`2^k <= naiveRecCalls (2*k)`, Lean Theorem 16). At `N = 30`, unmemoized recursion executes **`2,692,537`** calls vs **`31`** memoized DAG evaluations — an **`86,856x` compute blowup** (`memo_collapse_n30_x = 86856.03x`, Lean Theorem 17).
- **Breaks At:** Any `N >= 25` with branching overlapping subproblems.

## 3. `[NOT PROMISING]` Greedy Local-Choice Heuristic Without Matroid / Greedy-Choice Property
- **Idea:** Replace Bellman DP with greedy largest-step selection on non-canonical coin systems (`coins = [1, 3, 4], target = 6`).
- **Exact Failure Mode:** Greedy picks `4 + 1 + 1` (`3` coins), whereas exact Bellman DP finds `3 + 3` (`2` coins) — **`1.50x` (`50%`) suboptimal** (`greedy_coin_suboptimality_x = 1.50`).
- **Breaks At:** Any non-canonical additive state-transition graph lacking the greedy-choice property (even when optimal substructure holds).
