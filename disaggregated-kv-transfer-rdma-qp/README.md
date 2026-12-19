# Multi-QP RDMA Write-with-Imm Layer-Pipelined KV Transfer

Layer-pipelined RDMA `Write-with-Imm` KV transfer between disaggregated Prefill and Decode pools over 400 Gbps NDR/RoCEv2 fabrics, hiding `> 95%` of transfer latency behind prefill compute.

## Pathways Tested
- **Novel 1 (`LayerPipe-MultiQP-WriteImm`)**: Per-layer async `IBV_WR_RDMA_WRITE_WITH_IMM` striped across 8 RC QPs; hides **>= 95%** of KV transfer behind compute and cuts exposed TTFT stall by **>= 50x** vs bulk sync (`0` corruption, `0` ordering violations).
- **Novel 2 (`AdaptiveStrip-CongestionQP`)**: Dynamic QP stripe width (`>= 64 KiB`/QP) + ECN-aware congested-QP avoidance; cuts exposed stall by **> 30%** under ECN congestion and **> 10x** vs static 64-QP on short 256-token prompts.
- **Dead End D1 (`EndOfPrefill-BulkSync`)**: Blocking bulk transfer after all 80 layers exposes 100% of transfer time on TTFT.
- **Dead End D2 (`SingleQP-ECMP-Polarized`)**: Single-QP pipelining pins traffic to 1 ECMP path (35% BW), inflating exposed stall `> 2x`.
- **Dead End D3 (`Unbounded-64QP-SmallChunk`)**: Static 64-QP striping on 256-token prompts fragments layers into sub-4 KiB writes dominated by PCIe doorbell overhead (`> 10x` stall).

## Reproduction
```bash
/usr/bin/lean disaggregated-kv-transfer-rdma-qp/proofs.lean
python3 disaggregated-kv-transfer-rdma-qp/verify.py
pytest -q disaggregated-kv-transfer-rdma-qp/
```
