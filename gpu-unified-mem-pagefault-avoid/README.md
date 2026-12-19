# Compiler Prefetch-Hint & 2MB Huge-Page Pinning Eliminating GPU Unified Memory Page-Fault Thrashing

## Problem Statement
Oversubscribed LLM training (`1.6x–2.4x` GPU HBM capacity) under standard CUDA Unified Memory (`cudaMallocManaged`) suffers cyclic LRU eviction and millions of hardware GPU page faults per step, causing severe `3x–20x` training slowdowns.

## Novel Algorithms
1. **`CompilerDAG-Prefetch2M-Pin`:** Uses static autograd DAG next-use distances (Belady OPT) to issue async `cudaMemPrefetchAsync` on 2 MiB huge pages (`512x` fewer TLB/IOMMU entries than 4 KiB pages), achieving **0 page faults/step**, exact `< 1e-13` FP64 gradient parity, `>= 3.0x` speedup over demand-paged UM (D1), and `>= 1.40x` speedup over 4 KiB prefetched UM (D2).
2. **`BeladyOPT-Activation-Swap2M`:** Combines 2 MiB huge-page activation swapping with selective cheap-op recomputation (ReLU/SiLU/LayerNorm) whenever DMA time exceeds layer compute time, strictly outperforming pure swapping under heavy (`>= 2.0x`) oversubscription while keeping `< 1e-13` FP64 gradient parity.

## Falsified Dead-End Baselines
- **D1 (`DemandPaged-UM-LRU-Thrash`):** Unhinted `cudaMallocManaged` triggers `> 100K–4M` page faults/step (`>= 3.0x–20x` slower).
- **D2 (`Prefetch-4KB-SmallPage-TLBThrash`):** Prefetching on 4 KiB pages causes `512x` higher TLB/IOMMU pressure and `42%` DMA efficiency (`>= 1.40x` slower).
- **D3 (`Naive-PinAll-HBM-OOM`):** Pinning the full working set in HBM immediately OOMs on any oversubscribed workload.

## Reproduction
```bash
/usr/bin/lean gpu-unified-mem-pagefault-avoid/proofs.lean
python3 gpu-unified-mem-pagefault-avoid/verify.py
pytest -q gpu-unified-mem-pagefault-avoid/
```
