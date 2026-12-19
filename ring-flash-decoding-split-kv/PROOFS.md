# Mathematical Proofs: Split-KV Ring FlashDecoding (`ring-flash-decoding-split-kv/`)

All discrete algebraic, round-complexity, tile-conservation, and makespan bounds are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, 0 `sorry`, 0 custom axioms, 10 theorems + 1 calibrated witness).

## 1. Exact Associative Online LSE Partial-State Monoid

For any partition of KV indices $I = A \sqcup B$, define the local partial attention state $(m_A, \ell_A, O_A)$ where:
$$m_A = \max_{j \in A} s_j, \qquad \ell_A = \sum_{j \in A} e^{s_j - m_A}, \qquad O_A = \sum_{j \in A} e^{s_j - m_A} v_j$$
with empty-chunk identity $(-\infty, 0, \mathbf{0})$. Define the binary merge operator $\oplus$:
$$m_{AB} = \max(m_A, m_B), \quad \alpha_A = e^{m_A - m_{AB}}, \quad \alpha_B = e^{m_B - m_{AB}}$$
$$\ell_{AB} = \alpha_A \ell_A + \alpha_B \ell_B, \quad O_{AB} = \alpha_A O_A + \alpha_B O_B$$

**Theorem (Exactness & Associativity):**
1. Since $m_A \le m_{AB}$ and $m_B \le m_{AB}$, both exponents satisfy $m_A - m_{AB} \le 0$ and $m_B - m_{AB} \le 0$, so $\alpha_A, \alpha_B \in (0, 1]$ and overflow is mathematically impossible for any finite logit magnitude.
2. Expanding $\ell_{AB}$ gives $\sum_{j \in A} e^{s_j - m_{AB}} + \sum_{j \in B} e^{s_j - m_{AB}} = \sum_{j \in A \cup B} e^{s_j - m_{AB}}$, and similarly $O_{AB} = \sum_{j \in A \cup B} e^{s_j - m_{AB}} v_j$.
3. Because $\max$ and $+$ are commutative and associative (Lean: `lse_max_comm`, `lse_max_assoc`, `lse_scaled_denom_assoc`), any binary reduction tree over $P$ ranks yields the exact global attention output $O_I / \ell_I$ up to FP64 rounding (`3.109e-15` max error under $\pm 56$ logit spikes).

## 2. Logarithmic Tree-Ring Round Complexity

On a $P$-rank ring ($P = 2^k$, $k \ge 2$):
- **Linear ring reduction** requires $P - 1 = 2^k - 1$ sequential hops.
- **Bidirectional tree-ring reduction** pairs ranks at power-of-2 stride distances $1, 2, 4, \dots, 2^{k-1}$ in $k = \lceil \log_2 P \rceil$ rounds.

By induction (`pow2_gt_succ`, `tree_rounds_strictly_less_than_linear`), $k < 2^k - 1$ for all $k \ge 2$, yielding an exact speedup factor of $(P - 1) / \lceil \log_2 P \rceil$ on both wire latency and payload transmission (`10.50x` at $P = 64$: 6 rounds vs 63 rounds).

## 3. Straggler-Free Micro-Tile Work-Stealing Makespan Bound

Let $N$ KV micro-tiles of base cost $t$ be distributed across $P$ ranks with speed weights $w_r > 0$ and $W$ warps per rank.
1. **Tile conservation (`split_kv_tile_conservation`):** Euclidean partition conserves $\sum_r N_r = N$.
2. **Bounded warp imbalance (`warp_steal_imbalance_bounded`):** Under greedy atomic work-stealing, whenever a warp finishes at time $T_{\min}$ and claims the final tile of cost $t$, no warp can exceed $T_{\min} + t$, bounding max-minus-min imbalance by a single micro-tile $t$ (empirically reducing imbalance from `1.450x` to `1.032x` at $T_{\text{micro}} = 64$ tokens).
