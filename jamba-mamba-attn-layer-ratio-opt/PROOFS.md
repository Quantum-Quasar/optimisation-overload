# Formal Derivations & Proofs: `jamba-mamba-attn-layer-ratio-opt`

All 10 hybrid memory-savings, monotonicity, and pigeonhole gap-minimization theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms)** in `proofs.lean`.

## 1. Hybrid KV + SSM State Memory Decomposition
For an $L$-layer hybrid architecture with $k$ attention layers (per-layer KV cache $m_{\text{kv}}(N) = 2 H_{kv} N d b$) and $L - k$ Mamba SSM layers (constant per-layer state $m_{\text{ssm}} = d_{\text{inner}} (d_{\text{state}} + d_{\text{conv}}) b$):
$$M_{\text{hybrid}}(L, k) = k \cdot m_{\text{kv}} + (L - k) \cdot m_{\text{ssm}}.$$
Whenever $m_{\text{ssm}} < m_{\text{kv}}$ (always true at long context $N \ge 4\text{K}$), memory savings over a pure Transformer equal exactly $(L - k)(m_{\text{kv}} - m_{\text{ssm}})$ (`hybrid_mem_savings_exact`), strictly decreasing as $k$ decreases (`hybrid_mem_monotone_in_k`), and yielding an exact $8\times$ KV-cache reduction at the Jamba $1:7$ ratio (`jamba_1_7_kv_term_exact_8x`).

## 2. Pigeonhole Optimality of Uniform Strided Placement
Placing $k$ attention layers among $L$ total layers partitions the $L - k$ SSM layers into $k + 1$ consecutive runs (before the first attention layer, between consecutive attention layers, and after the last). By the pigeonhole principle (`pigeonhole_gap_lower_bound`), any placement has maximum consecutive SSM run $\ge \lfloor (L - k) / (k + 1) \rfloor$.

Uniform strided placement achieves `uniformMaxGap L k = L / (k + 1)` (strictly smaller than clustered top-only placement `clusteredMaxGap L k = L - k` whenever $k \ge 1$ and $L \ge 2k + 1$, via `uniform_gap_strictly_lt_clustered`). For $L = 64, k = 8$, uniform placement achieves an exact $8\times$ smaller max SSM gap (`7` vs `56`, `concrete_jamba64_gap_8x_reduction`).

## 3. Machine-Checked Theorem Index (`proofs.lean`)
1. `hybrid_at_L_eq_pure_attn`
2. `hybrid_at_zero_eq_pure_ssm`
3. `hybrid_mem_savings_exact`
4. `hybrid_strictly_less_mem_than_transformer`
5. `hybrid_mem_monotone_in_k`
6. `jamba_1_7_kv_term_exact_8x`
7. `uniform_gap_product_le_L`
8. `uniform_gap_strictly_lt_clustered`
9. `concrete_jamba64_gap_8x_reduction`
10. `pigeonhole_gap_lower_bound`
