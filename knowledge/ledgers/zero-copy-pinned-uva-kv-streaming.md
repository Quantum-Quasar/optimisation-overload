# Ledger: Zero-Copy Pinned UVA PCIe Gen6 KV Streaming for 4M+ Context
- **Directory:** `zero-copy-pinned-uva-kv-streaming/`
- **Audit Section(s):** `Wave 52 — Zero-Copy Pinned UVA PCIe Gen6 KV Streaming for 4M+ Context`
- **Verification Contract:** `python3 zero-copy-pinned-uva-kv-streaming/verify.py` (`PASS`), `/usr/bin/lean zero-copy-pinned-uva-kv-streaming/proofs.lean` (`PASS`), `pytest -q zero-copy-pinned-uva-kv-streaming/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 52 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`UVA-WarpPrefetch-RingKV`** | `[PROMISING]` | Serves `2M–8M` context in `< 1 GiB` GPU HBM (eliminating `0.69–2.75 TB` OOM), `< 1e-13` FP64 exact attention parity, `>= 1.15x` faster than D2 and `>= 4.0x` faster than D3. | Exact (`< 1e-13` FP64, `0` dropped tokens) | Bounded by PCIe Gen6 x16 (`128 GB/s`) when 100% of KV is cold |
| **`Adaptive-Hybrid-HBM-UVA-Tier`** | `[PROMISING]` | Strictly cuts PCIe bytes and latency below pure UVA by pinning sinks/recent/hot pages in HBM (`<= 64 GiB`) with exact `< 1e-13` FP64 parity. | Exact (`< 1e-13` FP64) | Best when hot/recent KV fraction fits in HBM budget |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 4M OOM wall (`> 1 TiB`), ring bounds, overlap hiding, and `> 4x` Gen6 vs pageable ratio. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `HBM-Only-KV-4M-OOM`** | `[NOT PROMISING]` | `0.69–2.75 TB` KV cache at `2M–8M` tokens -> immediate 192 GiB B200 OOM. | Exact baseline | Physically impossible on single-GPU HBM for `>= 2M` context |
| **Dead End D2: `Sync-CudaMemcpy-StopTheWorld`** | `[NOT PROMISING]` | `0%` compute/PCIe overlap + `15 us` host sync stalls per 16 MB chunk; `>= 1.15x` slower. | Exact | Synchronous host driver stalls serialize PCIe and FlashDecoding |
| **Dead End D3: `Unpinned-Pageable-Host-Bounce`** | `[NOT PROMISING]` | Pageable RAM CPU bounce copy caps bandwidth at `<= 28 GB/s`; `>= 4.0x` slower than zero-copy PCIe Gen6 UVA. | Exact | Unpinned host allocations cannot be DMA'd directly by GPU warps |

## Reusable Verified Primitives (For Other Problems)
- **`uva_ring_streamed_attention_fp64`** & **`hybrid_hbm_uva_attention_fp64`** (`zero-copy-pinned-uva-kv-streaming/simulator.py`): Exact online-softmax FlashDecoding reference over bounded circular ring + hybrid HBM/UVA tiers (`< 1e-13` parity).
- **Lean 4.36.0 UVA Streaming & Overlap Theorems (`zero-copy-pinned-uva-kv-streaming/proofs.lean`)**: 10 zero-dependency theorems (`kv_4m_exceeds_1tb_and_b200_oom`, `overlapped_strictly_beats_sync`, `pcie_gen6_over_4x_pageable_bounce`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Keep full 4M–8M context KV cache resident in GPU HBM.
  - **`breaks_at`:** `327,680 B/token * 4,194,304 = 1.374 TB` (`> 7x` over 192 GiB B200 HBM capacity; already OOMs at `2M` tokens = `687 GB`).
  - **`salvage`:** HBM should hold only hot sinks, recent sliding window, and the `< 1 GiB` circular prefetch ring.
  - **`closeness`:** Offload cold KV pages to host-pinned UVA memory (`UVA-WarpPrefetch-RingKV`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Stream KV chunks via synchronous `cudaMemcpy` with host synchronization between chunks.
  - **`breaks_at`:** Serializes PCIe transfer + `15 us/chunk` driver sync + FlashDecoding compute (`>= 1.15x` slower than overlapped warp prefetch).
  - **`salvage`:** Chunked tile streaming is valid once decoupled into warp-specialized async prefetch.
  - **`closeness`:** Use `UVA-WarpPrefetch-RingKV` with `RING_SLOTS = 4` circular staging.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Allocate host KV cache in standard pageable RAM (`malloc`) instead of pinned UVA memory (`cudaHostAllocMapped`).
  - **`breaks_at`:** Forces CPU bounce-buffer copy capping throughput at `<= 28 GB/s` (`> 4x` slower than `128 GB/s` PCIe Gen6 zero-copy UVA).
  - **`salvage`:** None for high-bandwidth streaming; pinned UVA allocation is strictly required.
  - **`closeness`:** Always allocate host KV pools as page-locked UVA memory.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Adaptive-Hybrid-HBM-UVA-Tier` with FP4/INT4 KV quantization to quadruple effective PCIe Gen6 token streaming bandwidth to `> 500 GB/s` BF16-equivalent.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 52 (Zero-Copy Pinned UVA PCIe Gen6 KV Streaming):** `[Empirical Note — Promising]` `UVA-WarpPrefetch-RingKV` and `Adaptive-Hybrid-HBM-UVA-Tier` enable exact `< 1e-13` FP64 attention over `4M–8M` context in `< 1 GiB` GPU HBM staging (`>= 4.0x` faster than pageable offload, `>= 1.15x` faster than sync `cudaMemcpy`) with `10` Lean 4.36.0 proofs (`zero-copy-pinned-uva-kv-streaming/`).
- **Wave 52:** `[Empirical Note — Not Promising / Falsified]` HBM-only 4M KV (`1.37 TB` OOM), synchronous `cudaMemcpy` offload, and pageable host bounce-buffer offloading (`<= 28 GB/s`, `>= 4x` slower) are falsified (`zero-copy-pinned-uva-kv-streaming/`).
