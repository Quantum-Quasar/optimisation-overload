# Proofs: Zero-Copy NCCL Broadcast + FP8 Weight-Refit Pipeline (<500ms)

All 10 theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms).

## 1. FP8 Wire Compression & `< 500ms` Certificates (Theorems 1–3, 10)
BF16 requires $2$ bytes/param whereas FP8 E4M3 with 128-element FP32 block scales requires $1 + 4/128 = 1.03125$ bytes/param ($132/256 < 52\%$ of BF16; `fp8_block_scale_under_52pct_of_bf16`). On 70B TP8 over IB 400G (`45 GB/s`) and 405B TP16 over IB 800G (`95 GB/s`), fused zero-copy FP8 NCCL broadcast finishes well under the `500ms` SLO (`ib400g_70b_fp8_under_500ms`, `ib800g_405b_fp8_under_500ms`).

## 2. Elimination of Host/Disk Bottlenecks (Theorems 4–6)
- **Disk Reload (D1):** Two NVMe/Lustre passes on 17.5 GB/rank at `12 GB/s` exceed `2900ms` (`disk_reload_70b_exceeds_2900ms`).
- **Host CPU Staging (D2):** Three PCIe/network hops on 17.5 GB/rank at `50 GB/s` exceed `1000ms` (`host_staging_70b_exceeds_1000ms`).
- **Zero-Copy CUDA-IPC / GPUDirect RDMA:** Eliminating both PCIe hops strictly lowers transfer latency (`zerocopy_eliminates_two_pcie_hops`).

## 3. Bucket Coalescing & Stream Pipelining (Theorems 7–9)
Coalescing 640 per-tensor NCCL calls into 16 layer buckets cuts launch overhead by `40x` (`bucket_coalescing_cuts_launches_40x`), pipelining quantization/broadcast/refit across 16 buckets strictly beats serialized execution (`pipeline_16buckets_beats_serial`), and skipping 8% frozen weights strictly shrinks active wire volume (`frozen_skip_cuts_payload`).
