# DeepEP Low-Latency Decode All-to-All RDMA Dispatch & Combine Kernel Overlap

## Problem Statement
Low-latency MoE decoding across `EP=16..64` GPUs over 400 Gb/s InfiniBand RDMA is bottlenecked by two All-to-All collectives per layer (`dispatch` and `combine`). Standard NCCL collectives pay host-CPU proxy RTT (~22 us), serialize comm with compute, and transmit full BF16 payloads, while naive persistent overlap kernels steal SMs from MoE GEMMs.

## Algorithms & Baselines
- **Novel Algorithm 1 (`DeepEP-IBGDA-FP8-ZeroProxy`):** One-sided GPU-initiated IBGDA RDMA puts + FP8 E4M3 block-quantized dispatch (~48.4% wire reduction) + atomic arrival counters.
- **Novel Algorithm 2 (`DualMicrobatch-ZeroSM-HookOverlap`):** Splits decode batch into 2 microbatches with zero-SM-stealing RDMA hook overlap (`dispatch_A || attn_B`, `gemm_A || dispatch_B`, `combine_A || gemm_B`), achieving `>= 1.35x` speedup vs NCCL, `>= 1.35x` vs SM-stealing comm, and `>= 1.24x` vs serial BF16 IBGDA.
- **Dead End D1 (`NCCL-BulkSync-HostProxy`):** Falsified by host-CPU proxy RTT and full barriers (`>= 1.35x` slower).
- **Dead End D2 (`SM-Stealing-Persistent-Comm`):** Falsified by stealing 36/132 SMs from GEMM (`>= 1.35x` slower).
- **Dead End D3 (`BF16-Unquantized-FullBarrier-RDMA`):** Falsified by `1.94x` heavier dispatch wire bytes and serial barriers (`>= 1.24x` slower).

## Reproduction
```bash
/usr/bin/lean moe-deepep-low-latency-rdma/proofs.lean
python3 moe-deepep-low-latency-rdma/verify.py
pytest -q moe-deepep-low-latency-rdma/
```
