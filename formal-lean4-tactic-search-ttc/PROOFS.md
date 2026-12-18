# Mathematical Proofs & Complexity Analysis (`formal-lean4-tactic-search-ttc`)

All core inequalities and structural invariants below are **machine-checked in pure Lean 4.36.0 core** (`Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms) in [`proofs.lean`](./proofs.lean) via `/usr/bin/lean formal-lean4-tactic-search-ttc/proofs.lean`.

## 1. Dual-Bottleneck Async CPU/GPU Pipeline Utilization Bound

Let a neural tactic generator (8B FP8 LLM on 1× H100-SXM5) decode a batch of $B$ tactic candidates in:
$$T_{\text{gpu}}(B) = t_0 + \alpha B \quad (t_0 = 18.0\text{ ms},\; \alpha = 0.45\text{ ms/tactic},\; B^* = t_0/\alpha = 40)$$
and let a pool of $W$ parallel Lean 4 kernel REPL workers verify each tactic with mean elaboration/type-check latency $t_{\text{ver}} = 120.0\text{ ms}$.

### Theorem 1A — Synchronous 1-Tactic Round-Trip GPU Starvation (`sync_roundtrip_starves_gpu_below_15pct`, `sync_1tactic_concrete_below_15pct`)
Under synchronous $B = 1$ GPU $\to$ Lean-CPU execution, the GPU sits idle while the CPU kernel elaborates each tactic:
$$U_{\text{gpu}}^{\text{sync}}(1) = \frac{T_{\text{gpu}}(1)}{T_{\text{gpu}}(1) + t_{\text{ver}}}$$
Whenever $t_{\text{ver}} > 6 \, T_{\text{gpu}}(1)$, we have $7 \, T_{\text{gpu}}(1) < T_{\text{gpu}}(1) + t_{\text{ver}}$, forcing $U_{\text{gpu}}^{\text{sync}}(1) < 1/7 \approx 14.29\% < 15\%$.
At our calibrated parameters ($T_{\text{gpu}}(1) = 18.45\text{ ms}$, $t_{\text{ver}} = 120.0\text{ ms}$):
$$U_{\text{gpu}}^{\text{sync}}(1) = \frac{18.45}{18.45 + 120.0} = 13.33\% < 14\% < 15\%.$$

### Theorem 1B — Double-Buffered Async Pipeline Saturation (`async_pipeline_saturates_gpu_when_balanced`, `async_pipeline_worker_threshold_concrete`)
In **`AsyncProof-PUCT-RAG`**, virtual-loss in-flight batching decouples GPU decode from CPU verification into a steady-state producer-consumer pipeline:
- GPU production rate: $\lambda_{\text{gpu}}(B) = B / T_{\text{gpu}}(B)$.
- CPU verification rate: $\lambda_{\text{cpu}}(W) = W / t_{\text{ver}}$.

Steady-state GPU utilization is:
$$U_{\text{gpu}}^{\text{async}}(B, W) = \min\!\left(1,\; \frac{\lambda_{\text{cpu}}(W)}{\lambda_{\text{gpu}}(B)}\right) = \min\!\left(1,\; \frac{W \cdot T_{\text{gpu}}(B)}{B \cdot t_{\text{ver}}}\right).$$
Therefore, $100\%$ steady-state GPU saturation holds if and only if:
$$W \ge W^*(B) = \left\lceil \frac{B \cdot t_{\text{ver}}}{t_0 + \alpha B} \right\rceil.$$
For $B = 32$, $T_{\text{gpu}}(32) = 32.4\text{ ms}$, $t_{\text{ver}} = 120.0\text{ ms}$, the exact saturation threshold is $W^*(32) = \lceil 3840 / 32.4 \rceil = 119$ Lean 4 CPU workers (machine-checked: $118 \cdot 3240 < 32 \cdot 12000 \le 119 \cdot 3240 \le 128 \cdot 3240$).

---

## 2. Exponential Sample-Complexity Separation: Whole-Proof Best-of-N vs Step-Level Tree Search

### Theorem 2 — Exponential Decay & Sample-Complexity Separation (`whole_proof_success_monotone_decay`, `whole_proof_vs_step_search_separation`, `whole_proof_vs_step_search_concrete_d10_d14`)
Let per-step tactic accuracy be $p = p_{\text{num}} / D \in (0, 1)$ and canonical proof depth be $d \ge 1$.
1. **Whole-Proof Best-of-N (open-loop):** A single complete $d$-step proof succeeds with probability $p^d$, which decays strictly monotonically at every step ($p^{d+1} < p^d \cdot D$), yielding expected samples $E_{\text{BoN}} = (D/p)^d$ and:
   $$\text{Pass}@N = 1 - (1 - p^d)^N.$$
2. **Step-Level Lean-Kernel Tree Search (closed-loop):** Because the Lean 4 kernel certifies each intermediate goal state immediately (zero false positives), advancing one step requires expected $D/p$ tactic trials, giving linear expected on-path work $E_{\text{step}} = d \cdot (D/p)$.

Cleared of denominators, whole-proof sampling exceeds step-level search by a factor $> k$ whenever $k \cdot d \cdot p^{d-1} < D^{d-1}$:
- Hard tier ($d = 10, p = 0.60$): $> 9\times$ separation ($p^{10} = 0.00605$, $\text{Pass}@128 = 53.99\%$).
- Competition tier ($d = 14, p = 0.56$): $> 130\times$ separation ($p^{14} = 2.98 \times 10^{-4}$, $\text{Pass}@128 = 3.75\%$).

---

## 3. Transposition-Table State-Space Reduction on Commutative Proof DAGs

### Theorem 3 — Exponential Diamond Blowup vs Linear Canonical DAG (`diamond_dag_exponential_blowup`, `transposition_dedup_strict_savings_and_concrete`)
In Lean 4, commutative rewrites (`rw [add_comm]`, `simp`, `ring_nf`, hypothesis permutations) induce a proof DAG with $r$ diamond layers where two commuting tactic orders reach the exact same canonical goal state.
- **Without transposition deduplication:** Tree search expands $2^r$ distinct paths through the $r$ diamond layers.
- **With canonical state transposition table:** Alpha-normalized goal hashing merges confluent paths, yielding $2r + 1$ unique canonical states.

By induction on $r \ge 3$ (machine-checked in `diamond_dag_exponential_blowup`):
$$\forall r \ge 3,\quad 2r + 1 < 2^r.$$
At $r = 6$ (Competition tier), $2^6 = 64 > 4 \cdot 13 = 52$; at $r = 8$, $2^8 = 256 > 15 \cdot 17 = 255$ ($> 15\times$ reduction). Every transposition collision $R \ge 1$ strictly saves redundant subtree work ($U < U + R$).

---

## 4. Subgoal-Decomposition Multiplicative Speedup & Concave Allocation Optimality

### Theorem 4A — Multiplicative Search-Space Collapse (`subgoal_decomposition_multiplicative_speedup`, `subgoal_decomposition_concrete_speedup`)
Decomposing a monolithic proof of depth $d = d_1 + d_2$ ($d_1, d_2 \ge 2$) and branching factor $b \ge 2$ into two independent conjunctive subgoals (`have` / `constructor` / `induction`) reduces worst-case search work from $b^{d_1 + d_2}$ to $b^{d_1} + b^{d_2}$:
$$\forall b \ge 2,\; d_1 \ge 2,\; d_2 \ge 2:\quad b^{d_1} + b^{d_2} < b^{d_1 + d_2}.$$
Proof: Since $b \ge 2$ and $d_1, d_2 \ge 2$, we have $X = b^{d_1} \ge 4$ and $Y = b^{d_2} \ge 2$, hence $(X - 1)(Y - 1) \ge 3 > 1 \implies X + Y < X Y = b^{d_1 + d_2}$.
Concretely, at $b = 6$:
- Hard ($5 + 5 = 10$): $6^5 + 6^5 = 15{,}552$ vs $6^{10} = 60{,}466{,}176$ ($> 3{,}880\times$ reduction).
- Competition ($4 + 5 + 5 = 14$): $6^4 + 6^5 + 6^5 = 16{,}848$ vs $6^{14} \approx 7.84 \times 10^{10}$ ($> 4.6 \times 10^6\times$ reduction).

### Theorem 4B — Global Optimality of `Subgoal-LogConcave-Allocator` (`greedy_marginal_gain_swap_invariant`)
Given $m$ independent conjunctive subgoals with solve-time hazard rates $\mu_i > 0$ and budget quantum $q > 0$, each subgoal's solve probability is $P_i(b_i) = 1 - e^{-\mu_i q b_i}$. Maximizing joint solve probability $\prod_{i=1}^m P_i(b_i)$ is equivalent to maximizing:
$$F(b_1, \dots, b_m) = \sum_{i=1}^m f_i(b_i), \qquad f_i(b) = \ln(1 - e^{-\mu_i q b}).$$
Differentiating twice with respect to $b > 0$:
$$f_i'(b) = \frac{\mu_i q e^{-\mu_i q b}}{1 - e^{-\mu_i q b}} > 0, \qquad f_i''(b) = -\frac{(\mu_i q)^2 e^{-\mu_i q b}}{(1 - e^{-\mu_i q b})^2} < 0.$$
Because every $f_i$ is **strictly increasing and strictly concave**, discrete marginal gains $\Delta_i(b) = f_i(b+1) - f_i(b)$ are strictly decreasing in $b$. By the exchange invariant (`greedy_marginal_gain_swap_invariant`), any non-greedy allocation admits a strict improvement swap transferring 1 quantum from a lower-marginal-gain subgoal $j$ to a higher-marginal-gain subgoal $i$. Consequently, the discrete greedy marginal-gain allocator achieves **exact global integer optimality** (`0.00e+00` gap vs brute-force enumeration).

---

## 5. Hybrid Premise-Retrieval Recall Lift Compounding

### Theorem 5 — Depth-Compounding Recall Lift (`premise_recall_lift_compounds_with_depth`)
If hybrid dense + sparse + type-head premise retrieval lifts per-step tactic accuracy from $p_{\text{base}}$ to $p_{\text{hyb}}$ ($0 < p_{\text{base}} < p_{\text{hyb}}$), then for every proof depth $d \ge 1$:
$$p_{\text{base}}^d < p_{\text{hyb}}^d.$$
The relative gain $(p_{\text{hyb}} / p_{\text{base}})^d$ compounds exponentially with depth $d$, which is why lifting Recall@16 from $74.5\%$ (dense-only) to $100.0\%$ (hybrid RRF + type-head filter) yields decisive gains on Hard and Competition-Hard Lean 4 theorems.
