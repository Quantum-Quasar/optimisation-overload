# Zero-Copy Pinned UVA PCIe Gen6 KV Streaming (`zero-copy-pinned-uva-kv-streaming`)

## Problem Statement
Serving 4M–8M context lengths for a 70B GQA-8 model requires `1.37–2.75 TB` of KV cache — immediately OOMing 192 GiB B200 GPUs. Naive host offloading via pageable RAM or synchronous `cudaMemcpy` collapses decode throughput under CPU bounce-buffer copies (`<= 28 GB/s`) and stop-the-world sync stalls.

## Pathways Tested
- **Novel Alg 1 (`UVA-WarpPrefetch-RingKV`):** Zero-copy pinned host KV pages mapped into GPU UVA over PCIe Gen6 x16 (`128 GB/s`) with warp-level async prefetch into a `< 1 GiB` circular ring, delivering exact `< 1e-13` FP64 attention parity, `>= 1.15x` speedup over D2, and `>= 4.0x` over D3.
- **Novel Alg 2 (`Adaptive-Hybrid-HBM-UVA-Tier`):** Keeps attention sinks + sliding recent window + hot KV pages in GPU HBM while streaming cold pages via UVA, strictly cutting PCIe traffic and latency with exact `< 1e-13` parity.
- **Dead End D1 (`HBM-Only-KV-4M-OOM`):** OOMs 192 GiB B200 at 2M–8M context (`0.69–2.75 TB`).
- **Dead End D2 (`Sync-CudaMemcpy-StopTheWorld`):** Exposes 100% of PCIe latency + host sync stalls (`>= 1.15x` slower).
- **Dead End D3 (`Unpinned-Pageable-Host-Bounce`):** CPU bounce copy caps bandwidth at `28 GB/s` (`>= 4.0x` slower).

## Reproduction
```bash
python3 zero-copy-pinned-uva-kv-streaming/verify.py
pytest -q zero-copy-pinned-uva-kv-streaming/
/usr/bin/lean zero-copy-pinned-uva-kv-streaming/proofs.lean
```
