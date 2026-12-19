# Proofs: Exact Lifetime-Interval Peak-Memory Minimization (Static Tensor-Arena Planning)

## 1. Static Tensor-Arena Formulation (Dynamic Storage Allocation)

Given intermediate tensors $i \in \{0,\dots,N-1\}$ with live intervals $[s_i, e_i]$ and byte footprints $w_i > 0$, static tensor-arena planning finds fixed byte offsets $o_i \ge 0$ minimizing peak arena memory $M$:
$$\min_{o_0,\dots,o_{N-1} \ge 0} M \quad \text{s.t.} \quad o_i + w_i \le M, \quad \forall i < j:\; ([s_i, e_i] \cap [s_j, e_j] \ne \emptyset) \implies (o_i + w_i \le o_j \lor o_j + w_j \le o_i).$$

## 2. Maximum-Clique Lower Bound & Left-Justification Dominance

1. **Clique Lower Bound:** At any execution step $t$, all live tensors $\{i : s_i \le t \le e_i\}$ form a pairwise-overlapping clique in the interval graph, so their assigned byte ranges are pairwise disjoint inside $[0, M)$. Hence:
   $$M \ge L^* = \max_t \sum_{i : s_i \le t \le e_i} w_i.$$
2. **Canonical Skyline Dominance:** Any optimal assignment can be left-justified (shifting each tensor downward until it hits `0` or another overlapping tensor's upper edge $o_j + w_j$) without increasing $M$. `Exact-BnB-IntervalILP-Planner` searches strictly over these canonical skyline offsets with clique lower-bound pruning.

## 3. Machine-Checked Lean 4 Theorems (`proofs.lean`)

Verified via `/usr/bin/lean graph-compiler-memory-plan-ilp/proofs.lean` (`Init` only, 0 `sorry`, 0 custom axioms):
1. `overlaps_symm`
2. `memDisjoint_symm`
3. `two_clique_lower_bound`
4. `three_clique_lower_bound`
5. `reuse_nonoverlapping_le_bump`
6. `reuse_strictly_beats_bump`
7. `left_shift_never_increases_peak`
8. `pow2_rounding_17_wastes_15`
9. `exact_opt_le_heuristic`
10. `peak_ge_single_tensor`
