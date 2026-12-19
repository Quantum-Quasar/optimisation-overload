# Proofs: Asymmetric Wire-Format KV Quantization & Layer-Pipelined RDMA Transfer

All 9 core theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `disaggregated-pd-kv-quant-wire/proofs.lean`.

## 1. Wire Payload Compression Bounds (`AsymKV-Wire-K4C-V2T / K4C-V4T`)
- **Theorem 1 (`wire_compression_gt_5x_k4_v2`):** Raw `K4+V2` (6 bits/pair) beats BF16 (32 bits/pair) by $> 5\times$ (`4.57x` net including per-channel K and group-32 per-token V FP16 metadata).
- **Theorem 2 (`wire_compression_exact_4x_k4_v4`):** Raw `K4+V4` (8 bits/pair) achieves exact $4\times$ raw reduction (`3.88x` net with metadata).
- **Theorem 3 (`rdma_transfer_strict_reduction`):** Strictly smaller wire payload strictly reduces RDMA transfer time on any positive-bandwidth link.

## 2. Outlier-Channel Quantization Dominance
- **Theorems 6–7 (`per_channel_step_le_per_tensor_step`, `outlier_range_amplification`):** Under persistent $\pm 12\sigma$ single-sign channel outliers in Keys, global per-tensor or per-token scaling inflates the quantization range by $K \gg 1$ across all normal channels, whereas asymmetric per-channel Key quantization isolates each outlier channel's range (`max_logit_err = 0.922, TVD = 0.0438` vs `3.420 / 0.1492` for per-tensor INT4 and `36.412 / 0.6171` for per-token INT2).
- **Theorem 8 (`asymmetric_k4_finer_than_int2`):** Allocating 4 bits to Keys provides a $4\times$ finer quantization grid ($2^4 = 16$ vs $2^2 = 4$ levels).

## 3. Layer-Pipelined RDMA Overlap (`LayerPipelined-RDMA-WireQuant`)
- **Theorem 4 (`layer_pipeline_dominates_bulk`):** For $L \ge 1$ layers, pipelined TTFT $t_c + (L - 1)\max(t_c, t_n) + t_n \le L(t_c + t_n)$.
- **Theorems 5 & 9 (`pipeline_hides_network_when_quantized`, `exposed_network_strictly_reduced`):** Once wire quantization compresses per-layer network transfer below layer compute ($t_{n,q} \le t_c$, here `1.19 ms <= 3.19 ms`), pipelined TTFT collapses to $L t_c + t_{n,q}$, exposing only a single layer's network transfer (`1.19 ms`, `98.8%` hidden vs `179.02 ms` exposed for pipelined BF16 and `430.70 ms` for bulk BF16).
