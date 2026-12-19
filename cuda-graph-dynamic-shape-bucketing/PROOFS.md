# Formal Proofs: Optimal DP & Divide-and-Conquer CUDA Graph Dynamic-Shape Bucketing

All 10 core theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Power-of-Two Cliff & Uniform Linear Blowup (`padding_overhead_decomp`, `power_of_two_cliff_waste`, `power_of_two_129_to_256_waste`, `uniform_grid_small_batch_blowup`)
- Padding shape $b = 2^k + 1$ to $g = 2^{k+1}$ wastes $2^k - 1$ slots (approaching $50\%$ of compute). Specifically, $b = 129 \to g = 256$ wastes $127$ slots ($49.61\%$).
- Under a uniform linear grid with step $32$, a latency-sensitive decode batch $b = 1 \to g = 32$ wastes $31/32 = 96.88\%$ of compute.

## 2. Exact Quadrangle Inequality for $O(K N \log N)$ Divide-and-Conquer DP (`quadrangle_inequality_step`, `quadrangle_inequality_exact`)
Let $C(i, j) = \sum_{r=i+1}^j p_r (f(s_j) - f(s_r))$ be the expected padding cost of covering shapes $s_{i+1} \dots s_j$ with bucket $s_j$. For any $a \le b \le c \le d$ with disjoint interval weights $w_{ab}, w_{bc}, w_{cd} \ge 0$ and monotone costs $f_c \le f_d$:
$$C(a, c) + C(b, d) \le C(a, d) + C(b, c)$$
because the $-\sum p_r f(s_r)$ terms cancel identically on both sides and the difference equals $w_{ab} (f_d - f_c) \ge 0$. By Yao's Quadrangle Inequality theorem, the optimal split index $\text{opt}(k, j)$ is monotonically non-decreasing in $j$, proving `MonotoneDC-GraphBucket` achieves an **exact `0.00%` optimality gap** in $O(K N \log N)$ time.

## 3. Monotonicity, Hybrid Crossover & VRAM Cap (`bucket_addition_monotone_cost`, `hybrid_eager_crossover`, `memory_budget_caps_buckets`, `exact_zero_pad_when_bucket_matches`)
- Inserting an intermediate bucket $m \in [x, b]$ strictly reduces or preserves padding ($m - x \le b - x$).
- CUDA Graph replay beats eager launch iff $L_{\text{graph}} + \text{pad\_cost} < L_{\text{eager}}$.
- Each captured graph consumes $M_g$ MB of VRAM, imposing a hard cap $K \le \lfloor M_{\text{cap}} / M_g \rfloor$.
