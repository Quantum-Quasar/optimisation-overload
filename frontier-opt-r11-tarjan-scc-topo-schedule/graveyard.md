# Graveyard: Rejected & Naive Graph-Scheduling / SCC Designs

All failure modes below are quantitatively reproduced by `sim.py` and asserted in `test_tarjan_topo_sched.py` / `verify.py`.

---

## 1. `[NOT PROMISING]` Naive Breadth-First (FIFO Kahn) Topological Scheduling (`schedule_bfs`)
- **Idea:** Schedule ready computation-graph ops in FIFO queue order (the default textbook Kahn topological sort).
- **Exact Failure Mode (`breaks_at`):**
  FIFO order opens **all** parallel branches and source tensors simultaneously before any branch finishes and frees its intermediates:
  - On `BinaryExprTree_h10` (`V = 2,047` ops, `1,024` leaves): BFS holds **`1,025.0`** buffers simultaneously vs Sethi-Ullman's **`12.0`** (**`85.42x`** peak RAM waste!).
  - On `TransformerMoE_2048` (`8` parallel expanded FFN/attention branches): BFS holds all 8 expanded `24 MB` branch intermediates at once (**`208.0 MB`** peak vs **`54.0 MB`** for Min-Peak — **`3.85x`** waste!).
  - On `UNetMultiScale_512` (`6` inverted-bottleneck branches): BFS peaks at **`416.0 MB`** vs **`160.0 MB`** (**`2.60x`** waste!).
- **Fix:** Use Sethi-Ullman heavier-subtree-first scheduling on trees and greedy net-memory-freeing / depth-first locality scheduling on general DAGs.

---

## 2. `[NOT PROMISING]` Naive $O(V^3)$ Transitive-Closure / All-Pairs Reachability SCC Detection
- **Idea:** Compute the full boolean reachability matrix $R$ via Floyd-Warshall ($O(V^3)$) or $V$ independent BFS traversals ($O(V(V + E))$) and group vertices with $R[u,v] \land R[v,u]$.
- **Exact Failure Mode (`breaks_at`):**
  For a realistic 2,048-op computation graph, $V^3 = 8.59 \times 10^9$ operations (~40 seconds in C / OOM-level slowdown in Python) vs Tarjan's single-pass $V + E = 4,737$ operations (**`> 1,800,000x`** fewer operations, `< 1 ms`!).
- **Fix:** Single-pass iterative Tarjan $O(V + E)$ computes all SCCs AND outputs them in reverse topological order simultaneously.

---

## 3. `[NOT PROMISING]` Recursive Python DFS Tarjan Implementation
- **Idea:** Implement Tarjan's algorithm using standard recursive function calls `strongconnect(v)`.
- **Exact Failure Mode (`breaks_at`):**
  Python's default call stack limit (`sys.getrecursionlimit() == 1000`) crashes immediately with **`RecursionError`** on any deep transformer/residual chain with $V \ge 1000$ (verified at `V = 2,500`: `recursive_dfs_overflowed = True`).
- **Fix:** Use an explicit heap-allocated DFS call stack `(vertex, next_neighbor_idx)` in `tarjan_scc_iterative`, which processes `V = 2,500+` chains cleanly in `< 2 ms` with zero recursion risk.
