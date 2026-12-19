# Ledger: GPUDirect Storage (GDS) NVMe-oF RAID-0/5 Stripe-Aligned Async Dataloader
- **Directory:** `gds-gpudirect-storage-nvme-raid/`
- **Audit Section(s):** `Wave 43 — GPUDirect Storage (GDS) NVMe-oF RAID-0/5 Stripe-Aligned Async Dataloader`
- **Verification Contract:** `python3 gds-gpudirect-storage-nvme-raid/verify.py` (`PASS`)
- **Last Updated:** Wave 43 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`GDS-StripeAligned-ZeroCopy`** (128 KB Stripe-Aligned NVMe-oF P2P DMA + Double-Buffered Async Prefetch) | `[PROMISING]` | **`61.44 GB/s`** (**`4.27x`** vs F1, **`11.19x`** vs F2), **`0.0 MB`** CPU bounce, **`9.500 ms`** step (**`4.42x`** vs F1, **`9.61x`** vs F2; 8.173 ms IO fully hidden) | **Yes** (`0` mismatches; 10 Lean 4 theorems) | Requires 128 KB-aligned multimodal tar/shard packing and PCIe P2P switch topology |
| **`GDS-RAID5-Degraded-GPUXor`** (Stripe-Aligned RAID-5 + On-GPU HBM Warp-Parallel XOR Rebuild) | `[PROMISING]` | **`60.16 GB/s`** in 1-drive degraded mode, **`8.471 ms`** IO, **`9.500 ms`** step (**`4.42x`** vs F1), **`0`** XOR recovery mismatches, `87.5%` usable capacity | **Yes** (bit-exact `BitVec 32` XOR recovery across all 7 data drives) | Breaks at $\ge 2$ simultaneous drive failures (requires RAID-6 / Reed-Solomon) |
| **`POSIX-PageCache-Bounce`** (F1) | `[NOT PROMISING]` | `14.40 GB/s`, `42.001 ms` step (`4.42x` slower), `1536.0 MB` host DRAM bounce & `1024.0 MB` PCIe traffic per 512 MB batch | Yes (DRAM/PCIe wall) | 3x host DRAM traffic + 2x PCIe crossings stall GPU compute (`gds_zero_cpu_bounce_bytes`) |
| **`Unaligned-Random-4KB-GDS`** (F2) | `[NOT PROMISING]` | `5.49 GB/s` (`11.19x` slower), `91.302 ms` step (`9.61x` slower), `3.636x` read amplification | Yes (IOPS/amp wall) | Sub-stripe 4 KB random offsets hit NVMe-oF IOPS ceiling & stripe boundary read-amp (`unaligned_read_amplification_strict`) |

## Reusable Verified Primitives (For Other Problems)
- **`verify_raid5_gpu_xor_recovery` (`gds-gpudirect-storage-nvme-raid/simulator.py`)**: Bit-exact single-drive RAID-5 XOR parity reconstruction kernel model in GPU HBM with zero host-CPU involvement.
- **`raid5_single_drive_exact_recovery` & `stripe_aligned_exact_stripe_count` (`gds-gpudirect-storage-nvme-raid/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs of exact `BitVec 32` RAID-5 recovery and zero read-amplification under stripe-unit alignment.
- **`double_buffer_hides_io_latency` (`gds-gpudirect-storage-nvme-raid/proofs.lean`)**: Formal proof of strict step-time reduction via async double-buffered prefetch.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Standard POSIX `read()` into Linux page cache followed by pinned host-memory copy and `cudaMemcpyH2D` (`POSIX-PageCache-Bounce`).
  - **`breaks_at`:** 512 MB multimodal batches on 8-GPU nodes (48 GB/s per-GPU host DRAM slice); 3x host DRAM traffic (`1536.0 MB`) and 2x PCIe crossings cap throughput at `14.40 GB/s` and stall step time to `42.001 ms` (`4.42x` slower than compute-bound `9.5 ms`).
  - **`salvage`:** Host page cache remains useful strictly for tiny hot metadata indices (`<100 MB`) that stay resident in RAM.
  - **`closeness`:** Viable only for compute-heavy text-only LLMs where dataloader bandwidth demand is `<2 GB/s` per GPU.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Direct GPUDirect Storage with unaligned 4 KB random reads across 128 KB RAID stripes (`Unaligned-Random-4KB-GDS`).
  - **`breaks_at`:** Random 4 KB offsets across 8x NVMe-oF drives (180k IOPS/drive); hits a `5.49 GB/s` IOPS wall with `3.636x` read amplification and `91.302 ms` step time (`9.61x` slower than stripe-aligned GDS).
  - **`salvage`:** GDS P2P DMA transport itself is sound when paired with offline 128 KB stripe-aligned shard packing (`GDS-StripeAligned-ZeroCopy`).
  - **`closeness`:** Works only when individual sample sizes are $\ge 128\text{ KB}$ and aligned to stripe boundaries.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `GDS-RAID5-Degraded-GPUXor` to GPU-accelerated Reed-Solomon (`k+2` RAID-6) for dual-drive fault tolerance on 24-drive JBODs.
- [ ] Compose `GDS-StripeAligned-ZeroCopy` with `video-codec-hw-nvdec-zero-copy/` for end-to-end zero-CPU-copy 4K video decoding into HBM.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 43 (GPUDirect Storage NVMe-oF RAID-0/5 Dataloader):** `[Empirical Note — Promising]` `GDS-StripeAligned-ZeroCopy` + `GDS-RAID5-Degraded-GPUXor` delivers `61.44 GB/s` (`4.27x` vs POSIX, `11.19x` vs unaligned 4 KB GDS), `0.0 MB` CPU bounce traffic, and hides I/O completely behind `9.5 ms` compute even in 1-drive degraded RAID-5 mode (`60.16 GB/s`, `0` XOR mismatches; 10 Lean 4 theorems verified). `[Empirical Note — Not Promising]` POSIX page-cache bounce stalls steps to `42.001 ms` (`1536 MB` DRAM traffic) and unaligned 4 KB GDS collapses to `5.49 GB/s` (`3.636x` read amplification).
