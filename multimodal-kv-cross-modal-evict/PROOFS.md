# Formal Proofs: Multimodal KV-Cache Cross-Modal Visual-vs-Text Eviction Budget Allocation

All 10 theorems are machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## Summary of Proven Theorems

1. **`kv_eviction_exact_conservation`**: Exact KV token conservation: $(N_v + N_t) - (B_v + B_t) = (N_v - B_v) + (N_t - B_t)$.
2. **`zero_eviction_identity`**: When $B_v = N_v$ and $B_t = N_t$, evicted token count is $0$.
3. **`kv_4x_compression_concrete`**: Concrete 4x KV compression (`75%` memory saved): $N_v=2048, N_t=256, B=576 \implies 4 \cdot 576 = 2304$.
4. **`proportional_split_starves_text_concrete`**: Proves Dead End D1 (`Proportional-UniformSplit`) starves text to $B_t = 64$ (evicting 75% of text tokens), whereas Cross-Modal Lagrange retains all $B_t = 256$ text tokens plus $B_v = 320$ visual heavy-hitters.
5. **`multi_image_anchor_conservation`**: Reserving $M \cdot k_{\text{anchor}} \le B_v$ per-image anchors leaves $B_v - M \cdot k_{\text{anchor}}$ slots for global cross-modal heavy-hitters.
6. **`kv_bytes_strict_reduction`**: KV cache memory bytes `4 * L * Hkv * d * B` strictly decrease whenever $B < N$.
7. **`marginal_gain_swap_strictly_improves`**: Moving 1 KV slot from visual ($g_v$) to text ($g_t > g_v$) strictly increases retained attention mass.
8. **`larger_budget_fewer_evicted`**: Larger kept budget strictly reduces evicted count.
9. **`zero_visual_fails_multi_image_anchor`**: Dead End D3 ($B_v = 0$) cannot satisfy even 1 anchor for $M \ge 1$ images.
10. **`kv_bytes_monotone`**: KV cache bytes are monotone in kept token budget $B$.
