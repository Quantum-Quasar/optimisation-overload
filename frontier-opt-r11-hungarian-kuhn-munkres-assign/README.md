# Kuhn-Munkres (Hungarian) $O(N^3)$ Optimal Bipartite Assignment

Primal-dual shortest-augmenting-path assignment (Kuhn-Munkres / Jonker-Volgenant with $O(N)$ `minv` slack caching) for **MoE Expert-to-GPU placement** and channel permutation. Eliminates both $O(N!)$ brute-force search and suboptimal greedy matching while returning an **independent strong LP duality optimality certificate** $(u, v)$ proving exact global optimality over all $N!$ permutations:

- **Dual feasibility:** $u_i + v_j \le c_{ij}$ for all $(i, j)$
- **Complementary slackness:** $u_i + v_{\pi(i)} = c_{i, \pi(i)}$ for all $i$
- **Zero duality gap:** $\sum_i u_i + \sum_j v_j = \sum_i c_{i, \pi(i)}$

## Formal Lean 4 Proofs (`proofs.lean`)
16 pure Lean 4 core (`Init`-only — zero `Mathlib`, zero `sorry`, zero custom `axiom`) theorems verified by `/home/spark/.elan/bin/lean proofs.lean`:
- **Finite Sum Algebra & Permutation Invariance:** `sumFin_add`, `sumFin_sub`, `sumFin_const`, `sumFin_mono`, `sumFin_congr`, `sumFin_update`, `swap_involutive`, `sumFin_swap`, and `sumFin_perm` ($\sum_i v_{\pi(i)} = \sum_j v_j$ for any bijection $\pi : \text{Perm } n$).
- **Weak LP Duality (`weak_duality_certificate`):** For any dual-feasible $(u, v)$ and any permutation $\pi$, $\sum_i u_i + \sum_j v_j \le \sum_i c_{i, \pi(i)}$.
- **Zero Duality Gap (`strong_duality_certificate_eq`):** Complementary slackness implies $\sum_i u_i + \sum_j v_j = \sum_i c_{i, \pi(i)}$.
- **Global Optimality (`complementary_slackness_strong_optimality`):** Tight dual-feasible $(u, v)$ certifies $\text{assignCost}(c, \pi) \le \text{assignCost}(c, \sigma)$ for **every** permutation $\sigma$.
- **Cost-Shift Invariance (`row_shift_cost_identity`, `row_shift_invariance`, `col_shift_cost_identity`, `col_shift_invariance`):** Subtracting $\delta$ from any row or column preserves exact optimal permutations.
- **Primal-Dual Update Safety (`potential_update_preserves_feasibility`):** Updating $u_i \mathrel{+}= \delta$ ($i \in S$), $v_j \mathrel{-}= \delta$ ($j \in T$) preserves dual feasibility everywhere.
- **Exponential Complexity Collapse (`cubic_beats_factorial`):** $n^3 < n!$ for all $n \ge 6$.

## Verified Benchmarks (`sim.py`, MoE Expert-to-GPU Placement)

| Cluster Size $N$ | Brute-Force $O(N!)$ | Greedy Cost (+Gap vs Opt) | Hungarian $O(N^3)$ Time | Hungarian Cost | Diff vs SciPy / BF | Duality Gap | Max Feas Viol |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **8** | 34.18 ms (`163.938`) | `166.020` (**+1.27%**) | **0.43 ms** (`79.5x` vs BF) | `163.938` | `0.0e+00` | `0.0e+00` | `2.2e-16` |
| **32** | Intractable ($32!$) | `5167.110` (**+15.51%**) | **1.84 ms** | `4473.303` | `0.0e+00` | `9.1e-13` | `1.1e-13` |
| **128** | Intractable ($128!$) | `78382.726` (**+4.58%**) | **14.56 ms** | `74949.179` | `0.0e+00` | `1.5e-11` | `1.0e-12` |
| **256** | Intractable ($256!$) | `312188.743` (**+1.51%**) | **36.78 ms** | `307550.152` | `0.0e+00` | `3.5e-10` | `4.5e-13` |

- **Naive $O(N^4)$ vs $O(N^3)$ `minv`-cached (`N = 64`):** `54.94 ms` $\to$ `5.47 ms` (**10.04× speedup**, `0.0e+00` diff).
- **Adversarial 2×2 Greedy Trap (`M = 1000`):** Greedy `1001.0` vs. Hungarian `4.0` (**250.2× worse**).

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
