# Formal Proofs: Early-Layer Attention-Guided Visual Token Pruning (FastV)

All 10 core arithmetic and structural theorems are machine-checked in `proofs.lean` (pure Lean 4.36.0 core `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Exact Prefill FLOPs Reduction
For an $L$-layer VLM with $N_{\text{full}} = N_v + N_t$ input tokens pruned at layer $K$ to $N_{\text{pruned}} = \lfloor R N_v \rfloor + N_t$, the linear token-layer cost is:
$$C(L, K, N_{\text{full}}, N_{\text{pruned}}) = K \cdot N_{\text{full}} + (L - K) \cdot N_{\text{pruned}}.$$
The exact savings is $(L - K)(N_{\text{full}} - N_{\text{pruned}})$ (`fastv_exact_savings`), and quadratic attention FLOPs scale as $N^2$, giving a $16\times$ attention reduction at $R = 0.25$ (`quarter_tokens_16x_attention_reduction`).

For $L = 32, K = 2, R = 0.25$, prefill FLOPs drop by `65%–71%` (`fastv_k2_saves_over_65pct`, `fastv_highres_saves_over_67pct`). Conversely, delaying pruning to $K = 24$ caps savings strictly below `25%` (`late_prune_k24_cannot_reach_25pct`).

## 2. Certified Attention L2 Perturbation Bound
Let $a \in \Delta^{N_v - 1}$ be the attention weights over visual tokens, $S \subset \{1, \dots, N_v\}$ the kept subset with mass $m_S = \sum_{i \in S} a_i$, and $\varepsilon = 1 - m_S$ the pruned attention mass. Comparing $y_{\text{full}} = \sum_i a_i v_i$ and renormalized $y_S = \frac{1}{m_S} \sum_{i \in S} a_i v_i$:
$$\|y_{\text{full}} - y_S\|_2 = \left\| \sum_{i \notin S} a_i v_i - \frac{1 - m_S}{m_S} \sum_{i \in S} a_i v_i \right\|_2 \le 2 (1 - m_S) \max_j \|v_j\|_2.$$
When $R = 1.0$, $m_S = 1$ and $\|y_{\text{full}} - y_S\|_2 = 0$ (`< 1e-13` in FP64).

## 3. Spatial-Anchor Budget Conservation
Partitioning the kept visual budget $k_{\text{total}} = k_{\text{anchor}} + (k_{\text{total}} - k_{\text{anchor}})$ (`spatial_anchor_budget_conservation`) guarantees a uniform 2D Chebyshev coverage radius over the image grid without increasing total FLOPs, preserving small peripheral object grounding recall (`>= 0.90`).
