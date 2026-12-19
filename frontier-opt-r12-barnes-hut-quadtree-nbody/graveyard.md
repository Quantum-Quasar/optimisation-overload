# Graveyard: Rejected Naive Long-Range N-Body / Geometric-GNN Designs

Each entry documents a naive long-range interaction or spatial-tree design that fails quantitatively or crashes compared to max-depth-bounded Barnes-Hut Quadtree approximation.

---

## 1. `[NOT PROMISING]` Exact `O(N^2)` All-Pairs Interaction for Large Geometric Graphs
- **Idea:** Evaluate all `N * (N - 1)` pairwise forces/messages directly across every node pair.
- **Breaks At:** `N >= 2000` nodes, where pairwise interactions explode quadratically (`3,998,000` at `N = 2000`; `24,995,000` at `N = 5000`).
- **Quantitative Failure Mode:**
  - At `N = 5000`, exact all-pairs requires **`32.04×`** more force evaluations (`24,995,000` vs `780,098`) and **`3.57×`** longer wall-clock time (`920.0 ms` vs `257.3 ms`) than level-synchronous Barnes-Hut at `theta = 0.5` (`1.53%` relative L2 error).

## 2. `[NOT PROMISING]` Unbounded Recursive Quadtree Subdivision Without Max-Depth Leaf Bucketing
- **Idea:** Subdivide every quadtree cell until every leaf holds at most `1` particle, without a `max_depth` ceiling.
- **Breaks At:** Any pair of coincident/duplicate particles (`pos[i] == pos[j]`, common in molecular conformers, overlapping mesh vertices, or quantized coordinates).
- **Quantitative Failure Mode:**
  - Triggers immediate **infinite recursion (`RecursionError`)** because two identical points always fall into the same quadrant regardless of box width `width / 2^depth`.
  - Fixed by capping subdivision at `max_depth` (verified in `test_coincident_duplicate_particles_safe_and_exact` and `max_depth_bucket_bounds_recursion`) and running direct pairwise summation inside multi-particle leaf buckets.

## 3. `[NOT PROMISING]` Aggressive Opening Angle `theta > 1.5` (e.g., `theta = 2.0`)
- **Idea:** Push opening angle `theta` past `1.5` to prune almost all internal nodes in 1–2 tree levels.
- **Breaks At:** `theta >= 1.5`, where `s / d < theta` accepts boxes wider than the distance to the query point (`s > d`), violating the well-separated distance bound `0 < d - s` (`well_separated_strictly_positive_distance`) and collapsing near-field clusters into a single distorted monopole.
- **Quantitative Failure Mode:**
  - At `N = 500, theta = 2.0`, relative L2 force error explodes above **`10%`** (over `12×` worse than `0.87%` at `theta = 0.5`).
