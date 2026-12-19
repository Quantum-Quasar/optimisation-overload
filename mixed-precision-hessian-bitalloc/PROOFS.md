# Mathematical Proofs: Mixed-Precision Bit Allocation via Exact Hutchinson Trace Knapsack DP

All 10 theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 `sorry`, 0 custom axioms).

## 1. Rademacher vs Gaussian Hutchinson Trace Variance
- For Rademacher probes $z_i \in \{-1, +1\}$, $z_i^2 = 1$ identically (`rademacher_sq_eq_one`), so on any diagonal Hessian $H = \text{diag}(h_1, \dots, h_n)$, $z^T H z = \sum_i h_i = \text{Tr}(H)$ with **exact zero variance** (`rademacher_exact_on_diag2`).
- In general, $\text{Var}_{\text{Rad}}(z^T H z) = 2\sum_{p \neq q} H_{pq}^2 \le 2\sum_{p \neq q} H_{pq}^2 + 2\sum_p H_{pp}^2 = \text{Var}_{\text{Gauss}}(z^T H z)$ (`rademacher_var_le_gaussian_var`).

## 2. Exact Multiple-Choice Knapsack DP & Bellman Optimality
- Uniform quantization distortion scales as $4^{-b}$ (`quant_mse_factor_per_bit`), giving a $4^6 = 4096\times$ dynamic range between 2-bit and 8-bit (`bit8_vs_bit2_distortion_ratio`).
- Optimal substructure (`mckp_bellman_optimal_substructure`) and budget monotonicity (`budget_monotonicity`) guarantee exact global optimality of the DP over $\{2, 3, 4, 6, 8\}$-bit choices, weakly dominating uniform 4-bit (`uniform_4bit_feasible`).
- Splitting each layer into 4 channel groups preserves exact bit-budget feasibility (`channel_group_refinement_preserves_budget`) while relaxing the uniform-per-layer constraint, so $\text{OPT}_{\text{channel}} \le \text{OPT}_{\text{layer}} \le \text{Uniform}$.

## 3. Greedy-Ratio Suboptimality Counterexample (`greedy_suboptimality_counterexample`)
With layer sizes `[5, 3, 3]` and budget `28` bit-units (base 2-bit uses `22`, leaving `6`):
- Greedy upgrades layer 0 (`size=5`, gain `50`, ratio `10.0`), stranding `1` bit-unit and yielding total cost **`170.0`** (`[3, 2, 2]`).
- Exact MCKP DP upgrades layers 1 & 2 (`size=3+3=6`, gain `28+28=56`), achieving global optimum **`164.0`** (`[2, 3, 3]`).
