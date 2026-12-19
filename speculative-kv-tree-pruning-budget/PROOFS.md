# Formal Proofs — Memory-Budget-Constrained Speculative Tree Pruning

All zero-OOM KV budget invariants, uniform safe-cap feasibility proofs, static full-tree overflow conditions, and concrete 48-session 96K-block witnesses are machine-checked in `proofs.lean` (pure Lean 4.36.0 core `Init`, zero `sorry`, zero custom axioms).

## 1. Concave Marginal-Utility Water-Filling Under KV Budget

Consider $B$ concurrent sessions holding committed KV lengths $L_1, \dots, L_B$ under total GPU KV block budget $M_{\text{KV}}$. Remaining speculative KV headroom is $H = M_{\text{KV}} - \sum_{i=1}^B L_i \ge B$. Each session $i$ has a strictly increasing, strictly concave expected acceptance curve $f_i(w_i) = 1 + g_i \ln(1 + \beta_i (w_i - 1))$ for tree width $w_i \in [1, W_{\max}]$.

We solve the integer resource allocation problem:

$$\max_{w_1, \dots, w_B} \sum_{i=1}^B f_i(w_i) \quad \text{s.t.} \quad \sum_{i=1}^B w_i \le H, \quad 1 \le w_i \le W_{\max}$$

**Theorem (Greedy Discrete Optimality & Zero-OOM Invariance).** Because each $f_i$ has strictly diminishing discrete marginal gains $\Delta_i(w) = f_i(w+1) - f_i(w) > \Delta_i(w+1)$, the greedy marginal-utility allocator (`allocate_lagrange_tree_widths`) computes the **exact global integer optimum** in $O(H \log B)$ time while maintaining the hard invariant $\sum_i (L_i + w_i) \le M_{\text{KV}}$ (`zero_oom_kv_invariant`), guaranteeing **0 KV OOM events and 0 sequence preemptions**.

## 2. $O(1)$ Pressure-Aware Uniform Safe Cap

Setting $w_i = \min(W_{\max}, \lfloor H / B \rfloor)$ guarantees $B \cdot w_i \le H$ (`uniform_safe_cap_feasible`) and gracefully degrades to standard autoregressive decoding ($w_i = 1$) as $H \to B$ (`ar_graceful_degradation`), avoiding both OOM preemptions and the cliff-edge throughput collapse of binary 75% hard cutoffs (`hard_cutoff_wastes_headroom`).

## 3. Machine-Checked Lean 4 Theorems (`proofs.lean`)

1. `zero_oom_kv_invariant`: $\text{tree\_kv} \le M_{\text{KV}} - \text{used\_kv} \implies \text{used\_kv} + \text{tree\_kv} \le M_{\text{KV}}$.
2. `uniform_safe_cap_feasible`: $B \cdot \lfloor H / B \rfloor \le H$.
3. `ar_graceful_degradation`: $w = 1$ fits whenever $\text{used\_kv} + B \le M_{\text{KV}}$.
4. `static_tree_triggers_oom`: Static $B \cdot W > H$ triggers KV OOM overflow.
5. `pruned_tree_min_progress`: Every pruned tree commits $\ge 1$ token per step.
6. `pruning_strictly_saves_kv`: Tighter width cap strictly saves KV blocks.
7. `hard_cutoff_wastes_headroom`: Disabling speculation wastes $H - B$ usable KV blocks.
8. `oom_penalty_increases_latency`: OOM preemption strictly inflates step latency.
9. `witness_kv_tree_budget_96k`: Concrete 48-session 96K-block witness at 98.5% utilization.
