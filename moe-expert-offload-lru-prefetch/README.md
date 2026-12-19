# Layer-$l$ Router-Lookahead Prefetching for Offloaded Cold MoE Experts (`moe-expert-offload-lru-prefetch`)

Achieves `> 95%` PCIe/NVMe transfer overlap for RAM/SSD-offloaded MoE inference on consumer and workstation GPUs (24GB–48GB VRAM) with exact `< 1e-13` FP64 output parity.

## Pathways Tested
- **Novel Alg 1 (`LayerL-Router-Lookahead-Prefetch`):** Predicts layer `l+1` cold misses during layer `l` compute (`> 95%` overlap, `< 1e-13` FP64 parity).
- **Novel Alg 2 (`Frequency-Tiered-LFU-LRU-Pinning-Prefetch`):** Pinned hot LFU VRAM tier + warm LRU ring + layer-`l` lookahead — eliminates cold-burst LRU thrashing, sustains `> 95%` overlap, cuts exposed stall `> 20x` vs D1, runs `>= 1.5x` faster than D1 and `>= 6.0x` faster than D3.
- **Dead End D1 (`Demand-Only-Synchronous-Offload`):** `0%` overlap; stalls on every cold expert miss.
- **Dead End D2 (`Pure-LRU-NoPinning-Thrash`):** Cold-tail bursts evict hot experts; reactive misses stall GPU.
- **Dead End D3 (`All-Expert-Sequential-Streaming`):** Streams all `E` experts every layer (`>= 6.0x` slower).

## Reproduction
```bash
python3 moe-expert-offload-lru-prefetch/verify.py
/usr/bin/lean moe-expert-offload-lru-prefetch/proofs.lean
pytest -q moe-expert-offload-lru-prefetch/
```
