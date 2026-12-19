# Graveyard: Rejected Naive Matrix-Chain Association Heuristics

This file documents three naive parenthesization heuristics that were tested, quantified, and rejected in favor of exact $O(N^3)$ DP backed by Lean 4 associativity proofs.

## 1. `[NOT PROMISING]` Always-Right Association Heuristic (`M_0 @ (M_1 @ M_2)`)
- **Idea:** Always right-associate matrix chains to mimic Linear Attention (`Q @ (K^T @ V)`) and MLA weight absorption (`x @ (W_UQ @ W_UK^T)`).
- **Exact Failure Mode:** On LoRA forward (`x : (1024, 2048)`, `B : (2048, 16)`, `A : (16, 2048)`), right-associating `x @ (B @ A)` materializes a full `2048 x 2048` adapter matrix before multiplying by `x`, causing a **`65.00x` FLOP blowup** (`always_right_lora_blowup_x = 65.0000x`, and `> 10x` real wall-clock slowdown) vs `(x @ B) @ A`.
- **Breaks At:** Any low-rank bottleneck chain `x @ B @ A` where `2 * r < d` (formally proven in Lean Theorem 14).

## 2. `[NOT PROMISING]` Always-Left Association Heuristic (`(M_0 @ M_1) @ M_2`)
- **Idea:** Evaluate tensor graphs strictly in left-to-right eager execution order (default PyTorch/JAX eager evaluation without graph re-association).
- **Exact Failure Mode:** On Linear Attention (`Q : (4096, 64)`, `K^T : (64, 4096)`, `V : (4096, 64)`), left-association materializes the `S x S` (`4096 x 4096`) attention matrix, causing a **`64.00x` FLOP blowup** (`always_left_lin_attn_blowup_x = 64.0000x`, formally proven in Lean Theorems 12 & 13). On the 6-matrix Transformer MLA+LoRA subgraph, naive left-to-right incurs an **`18.10x` FLOP** and **`13.27x` wall-clock** penalty.
- **Breaks At:** Any sequence-length-dominated attention or latent chain where `d < S` (or `d_c < S, D` in MLA, Lean Theorem 15).

## 3. `[NOT PROMISING]` Greedy Smallest-Adjacent-Pair Contraction
- **Idea:** Repeatedly contract whichever adjacent pair `(M_i, M_{i+1})` has the smallest immediate MAC cost `dims[i] * dims[i+1] * dims[i+2]`, avoiding $O(N^3)$ DP.
- **Exact Failure Mode:** On the bottleneck chain `[1000, 10, 1, 10, 1000]`, greedy immediately contracts `(10 x 1) @ (1 x 10)` (cost `100`), destroying the rank-1 bottleneck and forcing `10,100,100` total MACs vs DP's `1,020,000` MACs — a **`9.90x` FLOP regression** (`greedy_smallest_pair_over_dp_x = 9.9021x`).
- **Breaks At:** Any multi-matrix chain with a narrow interior bottleneck flanked by smaller-cost outer contractions; exact $O(N^3)$ DP is trivial in cost (`N <= 32` takes `< 50 us`) and globally optimal.
