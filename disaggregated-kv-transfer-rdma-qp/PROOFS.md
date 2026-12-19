# Proofs: Multi-QP RDMA Write-with-Imm Layer-Pipelined KV Transfer (`disaggregated-kv-transfer-rdma-qp`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Layer-Pipelined Makespan & Transfer Hiding
- **Theorems (`pipelined_strictly_beats_bulk`, `stall_reduction_80x_at_80_layers`, `transfer_bound_pipeline_still_beats_bulk`)**: Overlapping layer $l$ RDMA transfer with layer $l+1$ prefill compute reduces exposed transfer stall from $L \cdot t_x$ to $1 \cdot t_x$ whenever $t_x \le t_c$ (exact **80x** reduction on an 80-layer 70B model), and still strictly beats bulk sync even when $t_x > t_c$.

## 2. Exact `Write-with-Imm` Ordering & Multi-QP ECMP Aggregation
- **Theorems (`imm_tag_layer_roundtrip`, `imm_tag_req_roundtrip`, `decode_never_reads_stale_kv`)**: Packing `(req_id, layer_id)` into the 32-bit `IBV_WR_RDMA_WRITE_WITH_IMM` immediate field provides an exact bijection and enforces causal layer readiness (`start_decode >= tx_done`), guaranteeing 0 stale-KV reads.
- **Theorem (`multi_qp_beats_single_qp_over_2_5x`)**: Striping across 8 RC Queue Pairs (94% ECMP efficiency) yields $> 2.5\times$ higher effective wire bandwidth than 1 ECMP-polarized QP (35%).

## 3. Adaptive Stripe Sizing & Falsified Dead Ends
- **Theorems (`static_64qp_32x_more_doorbells`, `adaptive_qp_chunk_bound`, `ecn_aware_reduces_tail`)**: Sizing $Q^*$ to maintain $\ge 64\text{ KiB}$/QP avoids the 32x doorbell bloat of static 64-QP striping (D3) while ECN-aware rerouting cuts congested tail stall.
