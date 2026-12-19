# Mathematical Proofs: Hardware-Roofline Optimal GQA Head-Grouping Ratio Co-Design

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Exact KV Bandwidth Scaling & Zero-Copy Grouping
Let $H_q = H_{kv} \cdot G$. The KV-cache HBM footprint of GQA is $B_{\text{GQA}} = 2 H_{kv} S d \cdot \text{bpe}$, whereas MHA ($G=1$) requires $G \cdot B_{\text{GQA}}$ (`mha_kv_is_g_times_gqa`, `gqa_strictly_less_kv_than_mha`).
When GQA is implemented via `ZeroCopy-GQA-MMA-GroupedTile`, each KV head is loaded once (`zeroCopyTransfer`) and contracted with all $G$ query heads packed into the MMA `M` dimension (`gqa_head_index_in_bounds`). In contrast, naive `repeat_interleave` materializes expanded $K, V$ to HBM: reading $1\times$, writing $G\times$, and re-reading $G\times$ for a total of $(1 + 2G)\times$ HBM traffic (`zero_copy_beats_repeat_interleave`, `repeat_interleave_g8_is_17x`).

## 2. MMA Tile Occupancy & Roofline Saturation
Tensor Core MMA instructions require an `M` tile granularity $M_{\text{mma}}$ (16 on H100 `wgmma`, 32 on B200 `tcgen05`, 64 on Rubin `tcgen06`). When $M_{\text{eff}} = k \cdot M_{\text{mma}}$, zero lanes are wasted (`mma_tile_zero_padding_waste`). Once memory time drops below compute time (`mem <= compute`), further increasing $G$ toward MQA ($G = H_q$) yields zero roofline speedup (`roofline_compute_bound_saturation`) while incurring KV head-diversity quality loss.
