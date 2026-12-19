# Hopper/Blackwell Thread-Block Cluster DSMEM Multicast Reduction

Replaces L2/HBM split-K reduction with Hopper/Blackwell Thread-Block Cluster Distributed Shared Memory (DSMEM) tree and overlapped ring reduce-scatter, cutting split-K HBM traffic by exactly `4x` vs `atomicAdd` (`9x` vs two-kernel workspace) with `0` SM wave-quantization waste.

## Pathways Tested
- **Novel Algorithm 1 (`Cluster-DSMEM-TreeReduce-Multicast`)**: `C = 4` cluster TMA multicast + in-cluster binary-tree DSMEM reduction -> exact `4.0x` HBM traffic cut vs D1 (`9.0x` vs D2), `0` idle SMs, and `< 1e-13` FP64 parity.
- **Novel Algorithm 2 (`Cluster-DSMEM-RingOverlap-SplitK`)**: Pipelines ring DSMEM reduce-scatter with final K-slice WGMMA compute, cutting exposed reduction latency by `> 50%` below Alg 1 and beating D1 (`>= 1.15x`), D2 (`>= 1.25x`), and D3 (`>= 1.35x`).
- **Dead End D1 (`D1-Global-HBM-SplitK-AtomicAdd`)**: `4x` HBM traffic and `8x` L2 RMW traffic with atomic cache-line serialization.
- **Dead End D2 (`D2-TwoKernel-Workspace-Reduce`)**: `9x` HBM traffic (`4W + 4R + 1W`) plus second-kernel launch overhead.
- **Dead End D3 (`D3-Oversized-Cluster16-GridWaveQuant`)**: `C = 16` leaves `4` SMs permanently idle on H100 (132) & B200 (148) and incurs inter-GPC DSMEM hop latency.

## Reproduction
```bash
python3 cluster-dsmem-multicast-reduce/verify.py
/usr/bin/lean cluster-dsmem-multicast-reduce/proofs.lean
pytest -q cluster-dsmem-multicast-reduce/
```
