# Mathematical Proofs: Encoder-Output Cross-Attention KV Precomputation & Spatial-Tile Reuse

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Static Encoder Cross-KV Precomputation Invariance
In encoder-decoder VLMs (Flamingo, LLaMA-3.2-Vision) and audio models (Whisper), the encoder representation $H_{\text{enc}} \in \mathbb{R}^{N_{\text{enc}} \times D}$ is frozen across all $T_{\text{total}} = M \cdot T_{\text{dec}}$ multi-turn decode steps. Therefore $K_{\text{enc}} = H_{\text{enc}} W_K$ and $V_{\text{enc}} = H_{\text{enc}} W_V$ are step-invariant (`precomp_proj_count_one`, `multi_turn_proj_savings`), saving exactly $(M \cdot T_{\text{dec}} - 1) \cdot \text{projFlops}$ (`recompute_strictly_more_proj`).

## 2. Spatial-Tile SRAM Batch-Q Amortization
For a query block $Q_t \in \mathbb{R}^{B_q \times d}$ (from beam search, speculative drafting, or parallel multi-turn queries), partitioning $K_{\text{enc}}, V_{\text{enc}}$ into $\lceil N_{\text{enc}} / T_s \rceil$ tiles (`tile_cover_exact_count`) and keeping each tile double-buffered in SMEM (`sram_double_buffer_fits`) while accumulating exact online softmax across all $B_q$ queries simultaneously reduces cross-KV HBM traffic from $B_q \cdot B_{\text{KV}}$ to $1 \cdot B_{\text{KV}}$ (`spatial_tile_hbm_amortization`, `unbatched_kv_ratio_exact`).

## 3. Exactness vs. Lossy Spatial Pooling
Averaging $2\times 2$ spatial neighborhoods of $K_{\text{enc}}, V_{\text{enc}}$ before attention does not commute with the nonlinear softmax operator: $\text{softmax}(q^\top \bar{K}) \bar{V} \neq \text{softmax}(q^\top K) V$, causing $>0.05$ L-inf output error on fine-grained spatial features (e.g., dense OCR patches).
