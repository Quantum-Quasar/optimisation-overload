# Mathematical Proofs: PRM Step-Level Beam Pruning & Compute-Optimal Branching Factor

## 1. Step-Level Beam Pruning vs. Exponential Tree & ORM Decay
For a $D$-step reasoning problem with per-step validity probability $p_d$ and failure probability $q_d = 1 - p_d$:
- **ORM Terminal-Only Best-of-$N$:** A full trajectory succeeds with probability $\prod_{d=1}^D p_d$, which decays exponentially in $D$. Any error at step 1 wastes $D - 1$ downstream generation steps (`orm_wastes_doomed_trajectory`).
- **Exhaustive Unpruned Tree:** Expanding $b$ branches without pruning requires $\sum_{d=1}^D b^d = \Omega(b^D)$ expansions, strictly exceeding linear beam cost $D \cdot W \cdot b$ (`unpruned_tree_exceeds_beam`) and exhausting fixed FLOPs before reaching depth $D$.
- **Step-Level Beam Search $(W, b)$:** Expanding $b$ children per beam reduces single-step all-fail probability from $q_d$ to $q_d^b < q_d$ (`branching_reduces_step_failure`), while retaining $W \ge 3$ beams prevents a single Goodhart PRM false-positive spike from killing the valid prefix (`beam_width_strictly_dominates_greedy`).

## 2. Exact Log-Product Prefix Aggregation & Adaptive Reallocation
Cumulative prefix probability $\prod_{t=1}^d \hat{p}_t$ is accumulated in log space as $\sum_{t=1}^d \log \hat{p}_t$ with exact FP64 parity (`<1e-13`, `0` ranking mismatches). When top-1 PRM margin exceeds threshold $\tau$ on easy steps, collapsing width $W_d$ frees $\Delta$ expansions that are reallocated to high-error bottleneck steps ($p_d < 0.5$) while strictly conserving total step-FLOPs (`adaptive_reallocation_conserves_expansions`, `adaptive_budget_conservation`).
