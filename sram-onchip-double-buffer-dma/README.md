# On-Chip SRAM Scratchpad Double-Buffered DMA Tiling & Bank-Conflict Elimination

**Lab:** `sram-onchip-double-buffer-dma` (Wave 71 — Next-Gen Memory & Storage Fabrics)

## Problem Statement
Modern AI accelerators rely on software-managed on-chip SRAM scratchpads (e.g., 256 KiB across 32 banks) fed by asynchronous DMA engines to keep systolic/MAC arrays saturated. Achieving near-100% MAC utilization requires solving three coupled constraints simultaneously: fitting ping/pong double buffers inside `<= SRAM_cap`, eliminating 32-way SRAM bank conflicts on power-of-2 tile transpose reads, and choosing 2D tile aspect ratios whose arithmetic intensity hides DMA latency.

## Pathways Tested
- **Novel Alg 1 (`XOR-Swizzled-DoubleBuf-DMA`):** Double-buffered `(64, 64, 128)` ping/pong SRAM tiling with XOR bank swizzling `bank(r, c) = (c ^ r) mod 32`.
- **Novel Alg 2 (`Padded-Skewed-2D-Tile-Preload-DMA`):** Jointly optimal square-aspect `(256, 256, 128)` double-buffered tile (`AI = 128 FLOP/B`) + XOR bank swizzling + cross-tile software pipelining.
- **Dead End D1 (`SingleBuffer-SyncDMA-NoOverlap`):** Synchronous single-buffered DMA exposing 100% of DMA latency every K-step.
- **Dead End D2 (`Unswizzled-Pow2-Stride-BankStorm`):** Unswizzled power-of-2 stride `(256, 256, 128)` triggering 32-way bank-0 conflicts.
- **Dead End D3 (`Oversized-Tile-SRAM-Spill`):** Oversized `(256, 256, 256)` tile exceeding half-SRAM double-buffer budget and spilling to L2/HBM.

## Reproduction Commands
```bash
/usr/bin/lean sram-onchip-double-buffer-dma/proofs.lean
python3 sram-onchip-double-buffer-dma/verify.py
pytest -q sram-onchip-double-buffer-dma/
```
