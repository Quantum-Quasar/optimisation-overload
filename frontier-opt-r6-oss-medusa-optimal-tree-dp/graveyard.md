# Graveyard — Rejected & Failed Speculative Tree Topologies

Every entry below was evaluated on the Medusa 5-head Zipfian accuracy profile (`top1_base = 0.62`, `head_decay = 0.72`, `zipf_alpha = 1.65`) in `sim.py` and bounded in `proofs.lean`.

## 1. `[NOT PROMISING]` Pure Linear Speculative Chain (`Naive-Linear`, Top-1 Only)
- **Idea:** Draft only the single highest-probability chain `(0,), (0,0), (0,0,0), ...` with zero tree branching (classic single-sequence speculative decoding).
- **Why it fails:** Once head 1's top-1 token misses (`~38%` probability), the entire downstream chain is invalidated. Any budget beyond $K > D = 5$ cannot even be utilized.
- **`breaks_at`:** Breaks immediately for **$K \ge 8$**: saturates permanently at **`0.8734`** expected extra tokens vs. Medusa Greedy's **`2.0091`** at $K = 63$ (**`+130.0%`** gap).

## 2. `[NOT PROMISING]` Depth-1 Flat Width Tree (`Naive-Flat`, Pure Top-$K$ Breadth)
- **Idea:** Allocate all verification slots to depth-1 candidates `(0,), (1,), ..., (K-1,)` with no multi-token lookahead.
- **Why it fails:** Even with infinite breadth at depth 1, expected accepted extra tokens is strictly bounded above by $\sum_r p_{1, r} \le 1.0$, completely forfeiting multi-token speculative acceleration.
- **`breaks_at`:** Breaks at **$K \ge 8$**: caps permanently at **`0.9800`** expected extra tokens vs. Medusa Greedy's **`2.0091`** at $K = 63$ (**`+105.0%`** gap).

## 3. `[NOT PROMISING]` Naive Uniform Balanced Binary Tree (`Balanced-b2`, Fixed Fan-Out $b = 2$)
- **Idea:** Grow a symmetric binary tree level-by-level in BFS order with fixed branching factor $b = 2$ at every node.
- **Why it fails:** Wastes half its node budget on deep low-probability branches like `(1, 1, 1, 1)` (whose product probability is $< 0.001$) while completely missing high-probability shallow alternatives `(2,), (3,), (0, 2), (0, 3)`. Moreover, a full depth-5 binary tree only has $2 + 4 + 8 + 16 + 32 = 62$ nodes, saturating completely past $K = 62$.
- **`breaks_at`:** Breaks past **$K \ge 16$**:
  - `K = 32`: `1.3576` vs. Medusa Greedy `1.8125` (**`+33.5%`** lost).
  - `K = 63`: `1.3655` vs. Medusa Greedy `2.0091` (**`+47.1%`** lost).
  - `K = 128`: `1.3655` vs. Medusa Greedy `2.1680` (**`+58.8%`** lost).

## 4. `[NOT PROMISING]` Naive Uniform Balanced $b=3$ / $b=4$ Trees (`Balanced-b3`, `Balanced-b4`)
- **Idea:** Increase the uniform branching factor to $b = 3$ or $b = 4$ in BFS level-order to cover more shallow ranks.
- **Why it fails:** Fixed uniform fan-out forces every parent—both high-confidence `(0,)` and low-confidence `(2,)` or `(3,)`—to receive the exact same number of children. At $K = 63\text{--}128$, this starves the high-probability `(0, 0, ...)` spine of depth while flooding the tree with low-probability `(2, 2, ...)` and `(3, 3, ...)` leaves.
- **`breaks_at`:** Breaks across **$K \in [32, 128]$**:
  - `Balanced-b3` at `K = 63`: `1.6280` vs. Medusa Greedy `2.0091` (**`+23.4%`** gain for Greedy).
  - `Balanced-b3` at `K = 128`: `1.6631` vs. Medusa Greedy `2.1680` (**`+30.4%`** gain for Greedy).
  - `Balanced-b4` at `K = 128`: `1.8205` vs. Medusa Greedy `2.1680` (**`+19.1%`** gain for Greedy).
