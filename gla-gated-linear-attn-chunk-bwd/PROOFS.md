# Formal Derivations & Proofs: `gla-gated-linear-attn-chunk-bwd`

All 10 core complexity, memory-checkpointing, and log-space decay theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms)** in `proofs.lean`.

## 1. Exact Shifted Log-Space Chunkwise GLA Equivalence
Let $w_t = \log g_t \le 0$ for each token $t$. Within chunk $m$ (indices $0 \le i < C$), define the local cumulative log-gate $b_i = \sum_{r=0}^i w_r \le 0$. For any $0 \le j \le i < C$, $b_i - b_j = \sum_{r=j+1}^i w_r \le 0$, so $\exp(b_i - b_j) \in (0, 1]$ unconditionally—eliminating the `0 / 0 = NaN` underflow of naive $\gamma_i / \gamma_j$ ratios.

In negated log-space $p_i = -b_i \ge 0$, monotonicity $p_j \le p_i$ gives exact additivity (`logspace_shifted_prefix_additivity`) and telescoping (`logspace_decay_telescoping`: $(p_i - p_j) + (p_j - p_k) = p_i - p_k$).

## 2. Backward Recomputation & Complexity Bounds
- **Checkpoint Memory:** Storing only $M = N/C$ chunk-boundary states $H_m \in \mathbb{R}^{d \times d}$ reduces HBM state memory by an exact factor of $C$ (`exact_C_fold_state_mem_reduction`, `chunk_ckpt_strictly_less_than_token_mem`; at $N=128\text{K}, C=64$, `2048` vs `131072` states via `concrete_128k_c64_ckpt_64x`).
- **FLOPs Balance:** Intra-chunk FLOPs $2 N C d$ equal inter-chunk FLOPs $4 N d^2$ at $C = 2 d$ (`balanced_chunk_size_eq_2d`), and total chunkwise FLOPs strictly beat quadratic attention $2 N^2 d$ whenever $C + 2 d < N$ (`total_chunkwise_lt_quadratic`).
- **Exact FP64 Reverse-Mode Parity:** Recomputing intra-chunk $A$ and $dA$ in SRAM yields exact gradients $(dQ, dK, dV, dW)$ via reverse suffix sum $dW_r = \sum_{i \ge r} db_i$, verified to `<= 1.33e-15` FP64 max abs error.

## 3. Machine-Checked Theorem Index (`proofs.lean`)
1. `exact_C_fold_state_mem_reduction`
2. `chunk_ckpt_strictly_less_than_token_mem`
3. `chunk_partition_exact`
4. `intra_chunk_lt_quadratic`
5. `intra_chunk_64k_1024x_less`
6. `logspace_shifted_prefix_additivity`
7. `logspace_decay_telescoping`
8. `balanced_chunk_size_eq_2d`
9. `total_chunkwise_lt_quadratic`
10. `concrete_128k_c64_ckpt_64x`
