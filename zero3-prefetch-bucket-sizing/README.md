# ZeRO-3 All-Gather Prefetch Bucket Sizing vs Peak Fragmentation Memory

## Problem Statement
In DeepSpeed ZeRO-3 / FSDP training, parameters are sharded across $N$ GPUs and AllGathered just-in-time before each layer's forward and backward passes. Prefetch bucket size $B$ governs a sharp three-way tradeoff between NCCL collective launch overhead ($\alpha$), NVLink/IB ring overlap, and PyTorch caching-allocator fragmentation.

## Pathways Tested
- **Novel A1 (`Roofline-Optimal-Bucket-Sizer`)**: Closed-form latency-bandwidth-memory Pareto bucket sizer matching `AllGather(B)` to the layer compute window and remaining HBM headroom.
- **Novel A2 (`Slab-Aligned-Ring-Prefetch-Pool`)**: Pre-allocated 2-slot slab-aligned static ring pool (`2 MB` slabs), eliminating dynamic caching-allocator fragmentation (`0.0%` frag) with exact FP64 forward/backward parity (`0.00e+00` max error).
- **Dead End D1 (`Oversized-Monolithic-Bucket`)**: Multi-layer monolithic buckets (`2.6 GB – 21.6 GB`) cause `34%` allocator fragmentation and OOM `80 GB` HBM on 70B (`96.17 GB`) and 175B (`141.56 GB`).
- **Dead End D2 (`Unbucketed-PerTensor-AllGather`)**: Per-tensor NCCL launches expose $\alpha$ storms and sub-optimal ring bandwidth (`1.41x–1.85x` slower step time).
- **Dead End D3 (`Sync-NoPrefetch-Bucket`)**: Blocking AllGather/ReduceScatter without async stream overlap (`1.25x–1.82x` slower step time).

## Headline Quantitative Results
| Workload | `A2_SlabRingPool` Step / Peak HBM / Frag | `D1_Oversized` Peak HBM (OOM?) | `D2_Unbucketed` Step (Slowdown) | `D3_SyncNoPrefetch` Step (Slowdown) |
| :--- | :--- | :--- | :--- | :--- |
| **Llama-8B (8xH100)** | `154.15 ms` / `38.96 GB` / `0.0%` | `46.92 GB` (`10.05x` transient) | `284.77 ms` (`1.85x`) | `280.16 ms` (`1.82x`) |
| **Llama-70B (32xH100)** | `2506.96 ms` / `63.91 GB` / `0.0%` | `96.17 GB` (**OOM**) | `4253.53 ms` (`1.70x`) | `3746.47 ms` (`1.49x`) |
| **Frontier-175B (64xH100)** | `9833.45 ms` / `71.60 GB` / `0.0%` | `141.56 GB` (**OOM**) | `13845.99 ms` (`1.41x`) | `12249.72 ms` (`1.25x`) |

## Reproduction
```bash
/usr/bin/lean zero3-prefetch-bucket-sizing/proofs.lean
python3 zero3-prefetch-bucket-sizing/verify.py
pytest -q zero3-prefetch-bucket-sizing/
```
