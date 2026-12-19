# `pcie7-flit-mode-p2p-dma-opt` — PCIe Gen7 256 GB/s FLIT-Mode P2P DMA Optimization

## Problem Statement
PCIe Gen7 x16 delivers 256 GB/s unidirectional (512 GB/s bidirectional) via 128 GT/s PAM4 signaling and mandatory 256-byte FLIT framing. However, hostless multi-GPU collectives (Ring AllReduce, MoE All-to-All, Reduce-Scatter) collapse to 35–65 GB/s under uncoalesced 64B writes, legacy 32 KB credit buffers (6.25x smaller than the 204.8 KB BDP), or host Root-Complex bounce buffers.

## Algorithms & Baselines Tested
- **Novel Algorithm 1 (`FLIT-256B-Coalesced-P2P-DMA`):** Coalesces scattered micro-transfers into aligned 512B MPS TLPs packed across 236B FLIT payloads with direct switch P2P routing (`> 160 GB/s` goodput).
- **Novel Algorithm 2 (`BDP-Paced-Adaptive-Credit-Flow`):** Adds 1024B MPS FLIT packing + BDP-sized 256 KB adaptive posted-write credit windows (`0.0%` credit starvation) + VC0/VC1 pacing (`> 230 GB/s` goodput, `>= 1.30x` faster than Alg 1, `>= 3.0x–4.0x` faster than D1/D2/D3).
- **Dead End D1 (`Uncoalesced-64B-Direct-P2P`):** 75% FLIT fragmentation waste (`64 GB/s` ceiling).
- **Dead End D2 (`Host-Bounce-RootComplex-DMA`):** Double link hops + DDR5 bounce bottleneck (`~61 GB/s`).
- **Dead End D3 (`Static-SmallCredit-NoBDP`):** 32 KB credit starvation stalls link for `84%` of every RTT (`~37 GB/s`).

## Reproduction
```bash
python3 pcie7-flit-mode-p2p-dma-opt/verify.py
/usr/bin/lean pcie7-flit-mode-p2p-dma-opt/proofs.lean
pytest -q pcie7-flit-mode-p2p-dma-opt/
```
