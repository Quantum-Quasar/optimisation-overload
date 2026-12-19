# Zero-Stall NVMe + Host-RAM ZeRO-3 Optimizer Offload

**Wave 31–32 Research Lab** (`zero-offload-nvme-async-prefetch/`)

## Problem Statement
Training 70B-parameter Transformers on an 8-GPU (80 GB HBM) node requires `152.0 GB/GPU` under HBM-only ZeRO-3, causing immediate OOM. Offloading optimizer states to host RAM and NVMe SSDs eliminates OOM, but naive synchronous transfers or microbatches below the PCIe Gen6 / NVMe roofline crossover destroy GPU MFU.

## Methods Evaluated
- **Baselines:** `HBM-Only-ZeRO3` (compute upper bound, OOMs 80 GB HBM), `Sync-HostRAM-ZeRO3` (synchronous PCIe transfer without double-buffering).
- **Novel Algorithm 1 (`DoubleBuf-PCIe6-NVMe-Prefetch`):** Double-buffered host-RAM staging + full-duplex PCIe Gen6 x16 (128 GB/s) asynchronous prefetch overlapped with compute and asynchronous 8-drive NVMe RAID-0 (96 GB/s) ring-buffer streaming.
- **Novel Algorithm 2 (`Tiered-8bit-Opt-HotCold-Offload`):** Pairs BF16+SR weights + 8-bit AdamW $m/v$ states (exact **3.0x** NVMe traffic reduction: 8 vs 24 B/param R+W) with HBM pinning of the 4 low-compute hot layers.
- **Falsified Dead Ends:** `SingleBuf-Sync-NVMe-Offload` (D1: unoverlapped sync NVMe+PCIe) and `SmallBatch-Below-Roofline-Offload` (D2: $B=1 < B^*=1.258$ hardware wall).

## Headline Verified Results (70B, 80L, 8x80GB GPU, $S=1024, B=2$)
| Pathway | Step Time | Exposed Stall | Overlap Eff. | Peak HBM | Fits 80GB? | Achieved MFU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `HBM-Only-ZeRO3` (Upper Bound) | `1665.53 ms` | `0.00 ms` | — | `152.0 GB` | **No (OOM)** | `50.00%` |
| `Sync-HostRAM-ZeRO3` | `3853.03 ms` | `2187.50 ms` | — | `19.0 GB` | Yes | `21.61%` |
| **`DoubleBuf-PCIe6-NVMe-Prefetch`** | **`2201.17 ms`** | `535.64 ms` | `87.76%` | **`19.0 GB`** | **Yes** | `37.83%` |
| **`Tiered-8bit-Opt-HotCold-Offload`** | **`1679.20 ms`** | **`13.67 ms`** | **`99.69%`** | **`33.0 GB`** | **Yes** | **`49.59%`** |
| `SingleBuf-Sync-NVMe-Offload` (D1) | `6040.53 ms` | `4375.00 ms` | `0.00%` | `19.0 GB` | Yes | `13.79%` |
| `SmallBatch-Below-Roofline` (D2, $B=1$) | `2201.17 ms` | `1368.41 ms` | — | `19.0 GB` | Yes | `18.92%` (`62.2%` stall) |

## Reproduction
```bash
/usr/bin/lean zero-offload-nvme-async-prefetch/proofs.lean
python3 zero-offload-nvme-async-prefetch/verify.py
pytest -q zero-offload-nvme-async-prefetch/
```
