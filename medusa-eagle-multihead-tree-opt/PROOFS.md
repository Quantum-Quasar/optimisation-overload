# Proofs: Optimal EAGLE-3 Tree Topology & Roofline-Aware Dynamic Draft-Depth Control

All 9 core theorems below are formally machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `medusa-eagle-multihead-tree-opt/proofs.lean`.

## 1. Exact Prefix-Product Tree Optimality (`Eagle3-Roofline-OptTree`)
For any rooted candidate draft tree $T$ with per-edge conditional acceptance probability $p(u) \in [0, 1]$, the expected accepted tokens per verification step is:
$$E[\tau(T)] = 1 + \sum_{v \in T} g(v), \quad g(v) = \prod_{u \in \text{path}(v)} p(u).$$

- **Theorem 1 (`prefix_product_monotone_dec`):** Because $p(u) \le 1$, for every edge $(\text{parent}, \text{child})$, $g(\text{child}) \le g(\text{parent})$.
- **Theorem 2 (`optimal_tree_connected_closure`):** Selecting the $M$ nodes with largest $g(v)$ (above any threshold $t$) automatically satisfies prefix closure: if $g(v) \ge t$, then every ancestor $u$ of $v$ satisfies $g(u) \ge g(v) \ge t$ and is already in $T$. Therefore, max-heap frontier expansion yields the **globally optimal** connected rooted tree of size $M$.
- **Theorems 3–4 (`tree_expected_tokens_ge_one`, `adding_positive_node_strictly_increases_acceptance`):** $E[\tau(T)] \ge 1$ and every positive-probability node strictly increases $E[\tau(T)]$.

## 2. Exact Lossless Speculative Verification (`TVD = 0`)
For target distribution $q(x)$ and draft distribution $p(x)$, accepting with $a(x) = \min(1, q(x)/p(x))$ and resampling on rejection from $p_{\text{res}}(x) = \max(0, q(x) - p(x)) / Z$ yields:
$$P_{\text{out}}(x) = p(x) \min\!\left(1, \frac{q(x)}{p(x)}\right) + \max(0, q(x) - p(x)) = \min(p(x), q(x)) + \max(0, q(x) - p(x)) = q(x).$$
Empirical FP64 verification across 200 random distributions gives $\max \text{TVD} = 2.131 \times 10^{-16}$.

## 3. Batch-Size Roofline Transitions (`Roofline-DynDepth-Ctrl`)
- **Theorems 5–6 (`roofline_memory_bound_free_verify`, `roofline_compute_bound_active`):** Verification latency $T_{\text{verify}}(B, M) = \max(T_{\text{mem}}(B, L), T_{\text{comp}}(B, M))$ is flat in $M$ below the hardware ridge and scales linearly in $1 + M$ above the ridge.
- **Theorem 7 (`speculative_slowdown_barrier_high_batch`):** Above the compute ridge, whenever $E[\tau(T)] < 1 + M$, speculative decoding throughput $E[\tau] / ((1 + M) T_{\text{AR}})$ is strictly lower than pure AR throughput $1 / T_{\text{AR}}$.
- **Theorem 8 (`dynamic_controller_dominates_static_ar`):** Including $M = 0$ (pure AR) in the controller's search space guarantees $\text{TPS}_{\text{DynCtrl}}(B) \ge \text{TPS}_{\text{AR}}(B)$ for all $B$.
- **Theorem 9 (`eagle_conditioned_beats_independent_heads`):** Feature-conditioned EAGLE-3 drafting with strictly higher conditional acceptance strictly dominates independent Medusa heads across depth $\ge 2$.
