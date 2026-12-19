# Barnes-Hut `O(N log N)` Hierarchical Quadtree Multipole Approximation

Collapses `O(N^2)` all-pairs gravitational / Coulomb / geometric-GNN long-range interactions to `O(N log N)` via:
1. **Recursive 2D Quadtree Partitioning + `O(N)` Bottom-Up Monopole Aggregation:** Stores exact `(mass, com_x, com_y)` summaries at every internal node with a `max_depth` leaf-bucket safeguard for coincident particles.
2. **Opening-Angle Pruning (`s / d < theta`):** Replaces well-separated subtrees of width `s` at distance `d` with a single monopole evaluation; at `theta = 0.0`, visits every leaf for exact `O(N^2)` equivalence (`< 1e-12`).
3. **Level-Synchronous Vectorized Traversal:** Processes all active `(particle, node)` pairs at each tree depth in SIMD NumPy (`O(log N)` Python loop iterations total), beating vectorized `O(N^2)` in wall-clock time at `N = 2000, 5000`.

## Verified Benchmarks (`sim.py` — 2D Coulomb Kernel, Clustered Particles)

| Nodes `N` | `theta` | Exact Pairs | BH Interactions (Reduction) | Rel L2 Error | Exact (ms) | BH (ms) (Speedup) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `500` | `0.0` | `249,500` | `249,500` (`1.00×`) | **`2.12e-15`** | `8.2` | `45.8` (`0.18×`) |
| `500` | `0.3` | `249,500` | `59,847` (`4.17×`) | `0.20%` | `8.2` | `18.3` (`0.45×`) |
| `500` | `0.5` | `249,500` | `36,027` (`6.93×`) | **`0.87%`** | `8.2` | `19.6` (`0.42×`) |
| `2000` | `0.5` | `3,998,000` | `244,370` (**`16.36×`**) | **`1.36%`** | `180.8` | `128.3` (**`1.41×`**) |
| `5000` | `0.3` | `24,995,000` | `1,590,474` (**`15.72×`**) | **`0.46%`** | `920.0` | `282.3` (**`3.26×`**) |
| `5000` | `0.5` | `24,995,000` | `780,098` (**`32.04×`**) | **`1.53%`** | `920.0` | `257.3` (**`3.57×`**) |
| `5000` | `0.8` | `24,995,000` | `390,235` (**`64.05×`**) | `4.48%` | `920.0` | `306.4` (**`3.00×`**) |

## Lean 4 Formal Theorem Inventory (`proofs.lean` — Pure `Init`, 14 Theorems)

1. `evalList_append` — Distributivity of exact additive evaluation over list concatenation.
2. `monopole_merge_assoc` — Associativity of `(mass, momX, momY)` monopole aggregation.
3. `monopole_merge_comm` — Commutativity (quadrant order independence).
4. `monopole_empty_identity` — Two-sided identity of empty quadrant `(0, 0, 0)`.
5. `quadtree_mass_conservation` — Exact 4-quadrant mass conservation `M_parent = ∑ M_c`.
6. `quadtree_moment_conservation` — Exact 4-quadrant center-of-mass moment conservation `M_p · X_p = ∑ M_c · X_c`.
7. `theta_zero_never_prunes` — `¬(w < 0 * d)` for all `w, d`.
8. `barnes_hut_theta_zero_exact` — **Exact `theta = 0` Soundness Theorem**: structural induction proving `evalBH f dist 0 tree = evalList f (flattenLeaves tree)`.
9. `opening_angle_monotone` — Pruning monotonicity in `theta1 ≤ theta2`.
10. `monopole_distance_separation_bounds` — Triangle-inequality bound `d - s ≤ dist_p ≤ d + s`.
11. `well_separated_strictly_positive_distance` — `s < d → 0 < dist_p` (zero self-singularity).
12. `barnes_hut_strict_interaction_collapse` — `k < N - 1 → N * k < N * (N - 1)`.
13. `barnes_hut_10x_collapse_at_N2000` — Concrete `> 10×` interaction collapse at `N = 2000`.
14. `max_depth_bucket_bounds_recursion` — Termination invariant `depth ≤ D_max` on coincident particles.

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
