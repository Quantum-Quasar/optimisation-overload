# Mathematical Proofs: `verifiable-code-sandbox-pool-opt/`

All 9 core theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Little's-Law Concurrency & 100K Rollouts/Min Capacity
- **Theorem 1 (`littles_law_concurrency_bound`)**: Sustaining arrival rate $\lambda$ rollouts/s with per-rollout service time $T$ ms requires concurrency $C$ satisfying $1000 C \ge \lambda T$.
- **Theorem 2 (`cold_start_exceeds_node_capacity_f1`)**: At $\lambda = 1667$/s (100K/min) and cold-start $T_{\text{cold}} = 862$ ms, required concurrency exceeds a 128-vCPU node by $>11\times$ ($1667 \cdot 862 > 11 \cdot 128 \cdot 1000$).
- **Theorem 3 (`warm_pool_meets_100k_rpm_target`)**: At $C = 128$ vCPUs and warm CoW service time $T = 40$ ms, sustained capacity satisfies $128 \cdot 1000 \cdot 60 \ge 100{,}000 \cdot 40$ ($192{,}000$ rollouts/min).
- **Theorem 8 (`watermark_replenish_no_starvation`)**: Sizing the warm-pool low watermark $W_{\text{low}} \ge \lambda \cdot t_{\text{refill}}$ guarantees non-negative pool headroom during steady-state snapshot refill.

## 2. Copy-on-Write (CoW) Snapshot Memory Savings
- **Theorem 4 (`cow_snapshot_memory_strict_savings`)**: Sharing a read-only base image $M_{\text{base}} > 0$ across $N \ge 2$ microVMs with private dirty pages $M_{\text{dirty}}$ strictly reduces memory: $M_{\text{base}} + N M_{\text{dirty}} < N(M_{\text{base}} + M_{\text{dirty}})$.

## 3. Exact Fail-Fast Equivalence & Smith's-Rule Optimality
- **Theorem 5 (`fail_fast_exact_verdict_equivalence`)**: Structural induction over any boolean test outcome list proves `failFastVerdict xs = fullVerdict xs` identically (0 false positives, 0 false negatives).
- **Theorem 6 (`fail_fast_cost_le_full_suite`)**: For every test outcome sequence, `failFastCost xs <= fullCost xs`.
- **Theorem 7 (`dep_cache_hit_reduces_latency`)**: Whenever cached dependency mount/import time $t_{\text{hit}} < t_{\text{miss}}$, total rollout latency strictly decreases.
- **Theorem 9 (`smiths_rule_exchange_optimal`)**: For two independent tests $(c_1, q_1)$ and $(c_2, q_2)$ (fail probabilities scaled by $D$), running test 1 before test 2 minimizes expected execution cost iff $c_1 q_2 \le c_2 q_1$ (ascending $c_i / q_i$).
