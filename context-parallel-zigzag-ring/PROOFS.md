# Mathematical Proofs: Zigzag Ring Attention Load-Balanced Causal Chunk Pairing

All 10 theorems are machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## 1. Exact Causal Work Invariance
Partitioning sequence length $S$ into $2P$ equal chunks $0, 1, \dots, 2P-1$, chunk $k$ attends causally to $k$ full preceding chunks plus its own lower triangle, yielding $W(k) = 2k + 1$ half-square causal units.
Assigning rank $r \in \{0, \dots, P-1\}$ the symmetric pair $(r, 2P - 1 - r)$ gives:
$$W_{\text{zigzag}}(P, r) = (2r + 1) + (2(2P - 1 - r) + 1) = 4P$$
which is identically independent of $r$ (Theorem 1: `zigzag_work_invariant`; Theorem 2: `zigzag_zero_imbalance`). Total work across all $P$ ranks equals $P \cdot 4P = (2P)^2$, conserving the exact causal triangle area (Theorem 9: `zigzag_total_work_conservation`).

## 2. Contiguous Imbalance & 2x Bubble Elimination
Under naive contiguous sharding `(2r, 2r+1)`, rank $r$ performs $8r + 4$ units (Theorem 3), so bottleneck rank $P - 1$ performs $8P - 4$ units (Theorem 4). For $P \ge 2$, Zigzag strictly beats the contiguous bottleneck (Theorem 5) by exactly $4(P-1)$ units (Theorem 6), while contiguous max-to-min imbalance is exactly $2P - 1$ (Theorem 7), approaching a $2\times$ slowdown ($50\%$ cluster bubble) as $P \to \infty$.

## 3. Unmasked Full Ring & Communication Hiding
Computing full unmasked attention requires $8P$ units per rank, so Zigzag performs identically $2\times$ fewer FLOPs (Theorem 8: `zigzag_exact_2x_fewer_flops_than_unmasked`). With double-buffered P2P KV ring overlap, exposed communication vanishes whenever per-step compute $\ge$ per-hop KV transfer time (Theorem 10: `double_buf_ring_hides_comm`).
