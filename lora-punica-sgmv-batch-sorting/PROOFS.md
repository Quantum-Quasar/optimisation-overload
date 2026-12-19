# Proofs: Punica SGMV Batched LoRA Sorting & Rank Bucketing (`lora-punica-sgmv-batch-sorting`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Permutation Conservation & Segment Coalescing
- **Theorems (`permutation_conserves_batch_size`, `coalescing_reduces_segments`, `coalescing_saves_weight_loads`)**: Sorting a batch of $B$ tokens across $U$ unique adapters conserves batch size exactly and reduces segment count from $S_{\text{unsorted}} > U$ to $U$, strictly cutting HBM adapter weight reads ($U \cdot W < S_{\text{unsorted}} \cdot W$, falsifying D1).

## 2. Rank-Padding Bounds & 1D DP Optimality
- **Theorems (`padding_waste_exact`, `zero_padding_when_exact_bucket`, `two_bucket_beats_global_max_pad`, `dp_bucket_cost_le_global_pad`, `dp_bucket_cost_le_per_rank`)**: Proves exact padding overhead $R - r$, strict dominance of multi-bucket partitioning over global $r_{\max}$ padding (D2), and exact 1D DP optimality against both boundary extremes.

## 3. Kernel-Launch Fusion & Linear Rank Scaling
- **Theorems (`sgmv_fused_saves_launches`, `lora_rank_flops_linear`)**: Fusing $U$ adapters into $K < U$ SGMV bucket launches strictly reduces launch latency ($K \cdot t_{\text{launch}} < U \cdot t_{\text{launch}}$, falsifying D3), while LoRA projection FLOPs scale linearly with rank $r$.
