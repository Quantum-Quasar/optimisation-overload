# Mathematical Proofs: Megatron TP + Sequence Parallelism Activation Reduction & ReduceScatter Overlap

All 10 theorems are machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## 1. Exact Communication Volume Conservation
In Standard Megatron Tensor Parallelism across $T$ ranks, each Transformer sub-block (Attention and MLP) executes a ring AllReduce of volume $\frac{2(T-1)}{T} V$. Sequence Parallelism replaces each AllReduce with one ReduceScatter ($\frac{T-1}{T} V$) entering the LayerNorm/Dropout region and one AllGather ($\frac{T-1}{T} V$) exiting it:
$$V_{\text{RS}} + V_{\text{AG}} = \frac{T-1}{T} V + \frac{T-1}{T} V = \frac{2(T-1)}{T} V = V_{\text{AR}}$$
This holds identically per sub-block (Theorem 1: `sp_comm_volume_conservation`) and across the entire forward+backward Transformer layer (Theorem 10: `layer_total_comm_conserved`).

## 2. Exact $T\times$ Non-TP Activation Reduction
While TP shards linear-layer activations by $T$, LayerNorm, Dropout, and residual activations remain replicated ($T \cdot A_{\text{sp}}$) under Standard TP. Sequence Parallelism shards the sequence dimension across $T$ ranks (Theorem 9: `sp_sequence_conservation`), reducing non-TP activations by exactly $T\times$ (Theorem 2: `sp_exact_T_times_ln_activation_reduction`) and strictly lowering total activation HBM for all $T \ge 2$ (Theorem 3: `sp_strictly_reduces_total_activations`). The exact bytes saved per layer is $(T - 1) A_{\text{sp}}$ (Theorem 4), saving $7/8$ of LayerNorm/Dropout/Residual activations at $T = 8$ (Theorem 5).

## 3. Chunked GEMM + ReduceScatter Overlap & Zero Extra FLOPs
Splitting GEMM ($G$) and ReduceScatter ($R$) into $K \ge 2$ micro-chunks on concurrent SM/NVLink streams hides $(K - 1)/K$ of the collective latency whenever $G \ge R$ (Theorem 6: `chunked_rs_overlap_beats_blocking`; Theorem 7: `chunked_rs_exact_hidden_latency`). Unlike full activation recomputation—which adds a complete extra forward pass ($4 F_{\text{fwd}}$ vs $3 F_{\text{fwd}}$)—Sequence Parallelism incurs `0%` extra FLOPs (Theorem 8: `sp_beats_full_recompute_flops`).
