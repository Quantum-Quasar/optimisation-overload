# Mathematical Proofs: Fused Single-AllReduce Global Gradient-Norm Clipping vs Per-Layer Sync Overhead

All 10 theorems are machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## 1. Exact Associativity & Single-AllReduce Equivalence
For gradients partitioned across $N$ ranks and $L$ parameter tensors, global squared norm obeys:
$$G^2 = \sum_{\ell=1}^{L} \sum_{r=1}^{N} \|g_{r,\ell}\|_2^2 = \sum_{r=1}^{N} \left(\sum_{\ell=1}^{L} \|g_{r,\ell}\|_2^2\right)$$
Computing each rank's local scalar sum first and executing **1** global 8-byte scalar AllReduce produces the identical global squared norm as $L$ per-layer AllReduces (Theorem 1: `squared_norm_rank_layer_commute`; Theorem 2: `list_sum_add_commute`), while cutting collective count from $L$ to $1$ (Theorem 3) and keeping wire payload at a constant `8 bytes` instead of $8L$ bytes (Theorem 10).

## 2. Launch, Collective, and Host-Sync Latency Dominance
Fused multi-tensor clipping (`Fused-MultiTensor-SingleAllReduce-Clip`) launches 2 kernels (`_foreach_norm` + `_foreach_mul`), 1 scalar AllReduce, and `0` CPU-GPU host syncs. For all $L \ge 2$, it strictly beats per-layer AllReduce clipping (Theorem 4: `fused_beats_per_layer_allreduce`) and unfused per-tensor host-sync clipping (Theorem 5: `fused_beats_unfused_host_sync`), saving exactly $2(L - 1)$ kernel launches (Theorem 7) and $(L - 1)\alpha$ collective latency (Theorem 8). Overlapping local norm accumulation with the trailing backward ReduceScatter (`Async-Overlap-TwoStage-NormClip`) strictly reduces exposed clipping latency further (Theorem 6: `async_overlap_beats_fused`).

## 3. Local Per-Rank Clipping Direction-Distortion Counterexample
When shard gradient norms are imbalanced ($n_0 \le \tau^2 < n_1$), the global norm satisfies $n_0 + n_1 > \tau^2$, yet independent local clipping leaves rank 0 unclipped while scaling down rank 1 (Theorem 9: `local_clip_distorts_global_direction`), rotating the global gradient vector and introducing optimization bias.
