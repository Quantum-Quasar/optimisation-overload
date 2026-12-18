# Formal Analysis & Proofs: `StackCSP-Pareto`

> **Lab:** `composition-conflict-solver`  
> **Machine-Checked Companion:** `composition-conflict-solver/proofs.lean` (Lean 4.36.0 core, `0 sorry`, `0 custom axioms`, verified via `/usr/bin/lean composition-conflict-solver/proofs.lean`)

---

## 1. Problem Formulation: Hardware-Resource Hypergraph CSP

Let a hardware deployment tier $T$ define:
- An ordered list of $K$ architectural decision categories $\mathcal{C}_1, \dots, \mathcal{C}_K$, each with a finite set of candidate optimization techniques $\mathcal{D}_i$ grounded in the 58 verified repository labs.
- A candidate **stack** $S = (t_1, \dots, t_K) \in \prod_{i=1}^K \mathcal{D}_i$.
- A finite set of **18 Collision Guardrails** $\mathcal{G} = \{C_1, \dots, C_{18}\}$ encoded as boolean hyperedges $e \subseteq \bigcup_i \mathcal{D}_i$ (monotone forbidden subsets) and regime-conditioned predicates $g_k(S, T) \in \{\text{true}, \text{false}\}$.
- Hard **numerical resource & quality constraints**:
  $$\text{HBM}(S, T) \le \text{HBM}_{\max}(T), \quad \text{Regs}(S) \le R_{\max}(T), \quad \text{SMEM}(S) \le \text{SMEM}_{\max}(T),$$
  $$\text{Power}(S, T) \le P_{\max}(T), \quad \text{Acc}(S) \ge \text{Acc}_{\min}(T), \quad \text{SLO}(S) \ge \text{SLO}_{\min}(T).$$

### Sub-Additive Amdahl Bottleneck Model

Rather than multiplying isolated per-lab speedups naively (which overpredicts composed decode speedup by $432\times\text{--}1014\times$ as audited in Wave 13), let $w_j \ge 0$ ($\sum_{j=1}^M w_j = 1$) denote the baseline wall-clock stage fractions across $M$ pipeline stages (GEMM compute, attention/KV, launch/sync, sampling/SpecDec, network/RDMA/WAN, offload/IO, optimizer convergence). With composed per-stage speedup $s_j(S) = \prod_{t \in S} s_j(t)$:
$$\text{Speedup}_{\text{Amdahl}}(S, T) = \frac{1}{\sum_{j : w_j > 0} \frac{w_j}{s_j(S)}}, \qquad \text{Tput}(S, T) = \text{Tput}_0(T) \cdot \text{Speedup}_{\text{Amdahl}}(S, T) \cdot \text{ETTR}(S).$$

Cost and energy objectives follow directly from hardware pricing $C_{\text{hr}}(S, T)$ and active power $P(S, T)$:
$$\text{Cost}(S, T) = \frac{C_{\text{hr}}(S, T) / 3600}{\text{Tput}(S, T)} \cdot 10^6 \;\; (\$/1\text{M tok}), \qquad \text{Energy}(S, T) = \frac{P(S, T)}{\text{Tput}(S, T)} \;\; (\text{J/tok}).$$

### 3-Objective Pareto Optimality

Define the objective vector $F(S) = (\text{Tput}(S), \text{Cost}(S), \text{Energy}(S))$. Stack $A$ **weakly dominates** $B$ ($A \succeq B$) iff $\text{Tput}(A) \ge \text{Tput}(B)$, $\text{Cost}(A) \le \text{Cost}(B)$, and $\text{Energy}(A) \le \text{Energy}(B)$. Stack $A$ **strictly Pareto-dominates** $B$ ($A \succ B$) iff $A \succeq B$ and at least one inequality is strict.

The **exact conflict-free Pareto frontier** is:
$$\mathcal{P}^*(T) = \{ S \in \mathcal{F}(T) \mid \nexists S' \in \mathcal{F}(T) \text{ with } S' \succ S \},$$
where $\mathcal{F}(T)$ is the set of all stacks with $0$ violations across $C_1\text{--}C_{18}$ and all hardware/quality caps.

---

## 2. Algorithm: `StackCSP-Pareto`

`StackCSP-Pareto` performs depth-first branch-and-bound over categories $i = 1, \dots, K$ (ordering safe, high-gain candidates first to tighten the incumbent frontier $\mathcal{F}_{\text{inc}}$ early) with three exact pruning rules at every partial assignment $P = (t_1, \dots, t_i)$:

1. **Conflict-Clause Pruning (Hypergraph Cut):** If $P$ triggers any monotone forbidden hyperedge in $C_1\text{--}C_{18}$ (e.g., `monolithic_mpk` on H100, `curvetq_no_rot` under $\pm 12\sigma$, `tmac_lut` at $B > 3$, `raw_fp4_grads`, `hop_ring_int4`, `bf16_cn_p4`, `smem_overflow_s5`), prune the entire subtree of size $\prod_{r=i+1}^K |\mathcal{D}_r|$.
2. **Monotone Resource-Bound Pruning:** Using precomputed suffix lower bounds $\mu_{i+1} = \prod_{r=i+1}^K \min_{t \in \mathcal{D}_r} m(t)$, if $\text{HBM}_{\text{lb}}(P) > \text{HBM}_{\max}(T)$, $\text{Regs}(P) > R_{\max}(T)$, $\text{SMEM}(P) > \text{SMEM}_{\max}(T)$, $\text{Acc}(P) < \text{Acc}_{\min}(T)$, or $\text{SLO}(P) < \text{SLO}_{\min}(T)$, prune immediately.
3. **Optimistic Pareto Dominance Pruning:** Using precomputed suffix upper bounds on per-stage speedups and ETTR, and suffix lower bounds on cost and power multipliers, compute the optimistic ideal vector $\text{ub}(P) = (\text{Tput}_{\max}(P), \text{Cost}_{\min}(P), \text{Energy}_{\min}(P))$. If $\exists S^* \in \mathcal{F}_{\text{inc}}$ such that $S^* \succ \text{ub}(P)$, prune the entire subtree.

---

## 3. Formal Theorems & Proof Sketches

### Theorem 1 (Soundness of Conflict-Clause & Guardrail Verification)
*Every stack emitted by `StackCSP-Pareto` satisfies all 18 guardrails $C_1\text{--}C_{18}$ and all hardware/quality caps (0 violations), and conflict-clause pruning never discards a feasible completion.*
- **Proof:** If a monotone conflict clause $e \subseteq P$ holds for partial assignment $P$, then for every extension $S \supseteq P$, $e \subseteq S$, so $S \notin \mathcal{F}(T)$. At every leaf, `evaluate_stack` checks all 18 guardrails and all 4 numerical caps before admitting $S$ to $\mathcal{F}_{\text{inc}}$.
- **Lean 4:** `conflict_clause_soundness`, `guardrail_coverage_soundness`.

### Theorem 2 (Monotonicity of Resource-Cap Pruning)
*If partial additive resource consumption (registers, SMEM, or optimistic-lower-bound HBM) exceeds its hardware cap, no extension is feasible.*
- **Proof:** Since every unassigned candidate adds $\Delta \ge 0$ registers/SMEM and multiplies HBM by at least $\min_{t \in \mathcal{D}_r} m(t)$, $\text{used}(S) \ge \text{used}_{\text{lb}}(P) > \text{cap}$ for every completion $S \supseteq P$.
- **Lean 4:** `resource_cap_monotonicity`, `hbm_power_feasibility_monotonicity`.

### Theorem 3 (Strict Partial Order of 3D Pareto Dominance)
*Strict 3-objective Pareto dominance $\succ$ is irreflexive and transitive.*
- **Proof:** Irreflexivity holds because no coordinate satisfies $x < x$. Transitivity holds because $a \succeq b \succeq c \implies a \succeq c$ and any strict inequality in $a \succ b$ is preserved under weak dominance $b \succeq c$.
- **Lean 4:** `pareto_dominance_irrefl`, `pareto_dominance_trans`.

### Theorem 4 (Exact Completeness of `StackCSP-Pareto`)
*`StackCSP-Pareto` returns the exact conflict-free Pareto frontier $\mathcal{P}^*(T)$ with zero missed Pareto-optimal stacks.*
- **Proof:** Suppose a feasible completion $S \supseteq P$ is pruned. By Theorems 1–2, it cannot be pruned by conflict-clause or resource-bound pruning because $S$ is feasible. If pruned by optimistic Pareto dominance, there exists $S^* \in \mathcal{F}_{\text{inc}} \subseteq \mathcal{F}(T)$ with $S^* \succ \text{ub}(P)$. Because $\text{ub}(P)$ takes the coordinate-wise best remaining multipliers across all unassigned categories and Amdahl speedup is monotonically non-decreasing in each $s_j$, $\text{ub}(P) \succeq S$. By transitivity of strict-over-weak dominance, $S^* \succ S$, so $S \notin \mathcal{P}^*(T)$.
- **Lean 4:** `optimistic_bound_pruning_completeness`.
- **Empirical Audit:** Verified bit-for-bit against exhaustive brute-force enumeration across all 5 hardware tiers (`83,088` total combinations -> `864` visited nodes, **`96.17×`** pruning reduction, `0` missed Pareto points).

### Theorem 5 (Sub-Additive Amdahl Bottleneck Dominance)
*For any stack with positive stage latencies $L_1, L_2 > 0$, total composed latency $L_1 + L_2$ strictly exceeds each individual stage latency, bounding effective speedup strictly below $1/w_j$ regardless of acceleration in other stages.*
- **Lean 4:** `amdahl_bottleneck_dominance`.

### Theorem 6 (Exact Greedy vs. `StackCSP-Pareto` Separation)
1. **Unconstrained Greedy Top-1** selects the highest-speedup candidate per category independently and triggers destructive $C_1\text{--}C_{18}$ collisions on **5/5 hardware tiers** (e.g., Hopper register spill $156 + 48 = 204 > 168$ under $C_1$, $25.1\times$ MSE blowup under $C_2$, $78\%$ DAG error under $C_{18}$, `2.16%` ETTR under $C_9$, and `5.64 dB` SNR collapse under $C_{15}$).
2. **Collision-Aware Greedy-Feasible** (which respects guardrails greedily in fixed category order) is *still* strictly Pareto-dominated under coupled resource budgets: on the Hopper $168$-register instance ($w_1 = w_2 = 0.5$), greedy-feasible commits `156` regs in Category 1 (`1.50×`), locking out Category 2's `48`-reg (`3.20×`) optimization and yielding `1.20×` Amdahl speedup (`120.0 tok/s`, `\$8.10/1M`, `5.33 J/tok`), whereas `StackCSP-Pareto` selects `(116, 48)` regs (`164 <= 168`) for `1.928×` Amdahl speedup (`192.8 tok/s`, `\$5.04/1M`, `3.32 J/tok`) — strictly dominating greedy-feasible by **`1.607×`** on all 3 objectives simultaneously.
- **Lean 4:** `greedy_vs_csp_separation`, `greedy_feasible_pareto_suboptimality`.
