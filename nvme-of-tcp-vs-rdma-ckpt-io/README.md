# NVMe-oF TCP vs RoCEv2 RDMA Checkpoint Write-Amplification & Queue-Depth Optimization

**Lab:** `nvme-of-tcp-vs-rdma-ckpt-io` (Wave 71 — Next-Gen Memory & Storage Fabrics)

## Problem Statement
Distributed training of 70B–1T LLMs writes 64–256 GiB per node per checkpoint over 400GbE NVMe-oF storage fabrics. Standard NVMe-oF/TCP with 4 KiB unaligned writes saturates host CPUs on socket copies/CRC32C and triggers `3.8x+` SSD write amplification, while naive RoCEv2 RDMA with unbounded queue depth (`QD = 1024`) triggers PFC pause-frame storms across multi-node checkpoint bursts.

## Pathways Tested
- **Novel Alg 1 (`RoCEv2-StripeAligned-QD-Paced`):** 128 KiB flash-stripe-aligned RDMA WRITE + Little's Law queue depth `QD* = ceil(BW * RTT / IO_size)`.
- **Novel Alg 2 (`FDP-Adaptive-ECN-RoCEv2-DoubleRing`):** NVMe Flexible Data Placement (FDP) RUH stream segregation (`WAF = 1.00`) + ECN-aware dynamic QD pacing (`0%` PFC pause) + double-buffered pinned RDMA ring.
- **Dead End D1 (`NVMeoF-TCP-Unaligned-4KB`):** Kernel NVMe-oF/TCP with 4 KiB unaligned writes.
- **Dead End D2 (`RoCEv2-Unbounded-QD-PFCStorm`):** Unbounded `QD = 1024` RoCEv2 RDMA without ECN pacing.
- **Dead End D3 (`NVMeoF-TCP-ZeroCopy-SmallBurst`):** `MSG_ZEROCOPY` TCP with 16 KiB partial-stripe bursts.

## Reproduction Commands
```bash
/usr/bin/lean nvme-of-tcp-vs-rdma-ckpt-io/proofs.lean
python3 nvme-of-tcp-vs-rdma-ckpt-io/verify.py
pytest -q nvme-of-tcp-vs-rdma-ckpt-io/
```
