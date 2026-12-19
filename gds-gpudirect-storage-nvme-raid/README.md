# GPUDirect Storage (GDS) NVMe-oF RAID-0/5 Stripe-Aligned Async Dataloader (`gds-gpudirect-storage-nvme-raid/`)

## Problem Statement
Multimodal petabyte-scale training (4K video frames + image/audio shards) requires streaming 512 MB+ batches per step from 8x Gen5 NVMe-oF drives (112 GB/s raw) into GPU HBM within a 9.5 ms compute budget. Traditional POSIX `read()` + host page-cache bounce buffers saturate host DRAM and double PCIe root-complex crossings, while naive unaligned 4 KB GDS reads hit the NVMe-oF IOPS wall and partial-stripe read amplification.

## Pathways & Headline Results
| Pathway | Verdict | Effective BW (GB/s) | I/O Time (ms) | Step Time (ms) | CPU Bounce (MB) | Exact? |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`GDS-StripeAligned-ZeroCopy`** (Novel 1) | `[PROMISING]` | **61.44** | **8.173** | **9.500** (**4.42x** vs F1, **9.61x** vs F2) | **0.0** | Bit-exact (`0` mismatches) |
| **`GDS-RAID5-Degraded-GPUXor`** (Novel 2) | `[PROMISING]` | **60.16** | **8.471** | **9.500** (**4.42x** vs F1, 1-drive fault tolerant) | **0.0** | Bit-exact (`0` mismatches, 64/64 words) |
| `POSIX-PageCache-Bounce` (F1) | `[NOT PROMISING]` | 14.40 | 36.522 | 42.001 | 1536.0 | Exact (DRAM/PCIe bottleneck) |
| `Unaligned-Random-4KB-GDS` (F2) | `[NOT PROMISING]` | 5.49 | 91.302 | 91.302 (`3.636x` read amp) | 0.0 | Exact (IOPS & read-amp wall) |

## Reproduction
```bash
/usr/bin/lean gds-gpudirect-storage-nvme-raid/proofs.lean
python3 gds-gpudirect-storage-nvme-raid/verify.py
pytest -q gds-gpudirect-storage-nvme-raid/
```
