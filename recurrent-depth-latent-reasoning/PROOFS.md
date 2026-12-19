# Mathematical Proofs: Test-Time Recurrent-Depth Latent-Space Reasoning

All 10 core constant-KV scaling, Banach contraction, adaptive-halting, and non-contractive blowup theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `proofs.lean`.

## 1. Constant-KV Memory & Parameter-Sharing Scaling
A prelude-core-coda recurrent transformer executes $P$ prelude layers, $K$ iterations of a shared $R$-layer core block in-place at the current token position, and $C$ coda layers.
- **Theorem 1 (`constant_kv_vs_cot_linear_growth`)**: For any $K \ge 2$ and per-token KV footprint $M \ge 1$, recurrent KV memory $(T + 1) M$ is strictly smaller than explicit chain-of-thought KV memory $(T + K) M$.
- **Theorem 2 (`cot_kv_memory_ratio_k_fold`)**: Pure reasoning KV overhead is $K \cdot M$ for explicit CoT vs. $1 \cdot M$ for recurrent latent reasoning (exact $K$-fold ratio, falsifying F1).
- **Theorem 8 (`cot_quadratic_attention_overhead`)**: Explicit CoT attention pairs $(T + K)^2 = T^2 + 2TK + K^2 > T^2$ incur quadratic overhead for every $K \ge 1$.
- **Theorem 3 (`recurrent_total_layer_cost`)** & **Theorem 9 (`recurrent_parameter_sharing_savings`)**: Total layer evaluations equal $(P + C) + KR$ while sharing $R$ core layers across $K$ loops saves $(K - 1)R$ unique parameter blocks.

## 2. Exact Banach Contraction & A-Posteriori Adaptive Halting
When the recurrent operator $F(h) = W h + b$ has spectral radius $\rho = \|W\|_2 < 1$, Banach's fixed-point theorem guarantees a unique fixed point $h^* = (I - W)^{-1} b$ and the a-posteriori residual bound:
$$\|h^{(k)} - h^*\|_2 \le \frac{\rho}{1 - \rho} \|h^{(k)} - h^{(k-1)}\|_2.$$
- **Theorem 5 (`contraction_monotone_residual`)**: Integer-scaled contraction `den * d_next <= num * d_curr` with `num <= den` guarantees monotone non-increasing residuals `d_next <= d_curr`.
- **Theorem 6 (`aposteriori_banach_certificate`)**: Cross-multiplying by $(1 - \rho) > 0$, if `(den - num) * err <= num * step` and the halting gate `num * step <= (den - num) * eps` triggers, then `err <= eps` is certified unconditionally.
- **Theorem 4 (`adaptive_halting_compute_savings`)** & **Theorem 10 (`halting_budget_upper_bound`)**: Halting at $k < K_{\max}$ strictly reduces core compute ($k R < K_{\max} R$, falsifying F3) while clamping to $\min(k_{\text{halt}}, K_{\max})$ enforces a hard latency ceiling.
- **Theorem 7 (`noncontractive_exponential_growth`)**: Without spectral contraction ($g \ge 2$), state norms grow exponentially ($g^{k+1} \ge 2 g^k$, falsifying F2).
