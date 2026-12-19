# Ledger: Zero-Copy NVDEC Hardware Video Decoding & GOP-Aware Dataloader Scheduling
- **Directory:** `video-codec-hw-nvdec-zero-copy/`
- **Audit Section(s):** `Sec 4.8 / Sec 6.6 (Wave 39 — NVDEC Zero-Copy & GOP-Aware Video Dataloading)`
- **Verification Contract:** `python3 video-codec-hw-nvdec-zero-copy/verify.py` (`PASS`)
- **Last Updated:** Wave 39 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`NVDEC-ZeroCopy-RingPool`** | `[PROMISING]` | `0` `cudaMalloc` calls, `3.57x` lower PCIe transfer (`849.92` vs `3,037.50 MB`), `9.08x` faster pipeline (`3,616.15` vs `32,817.35 ms`) vs `CPU-FFmpeg-PCIe-SyncLoader` | Exact BT.709 FP64 (`0.00e+00` rel $L_2$; 9 Lean 4.36.0 theorems) | Without global GOP coalescing, local windowing still incurs `22.38x` decode amplification on long GOPs |
| **`GOP-Coalesced-Keyframe-Scheduler`** | `[PROMISING]` | Cuts decode amplification `4.62x` (`6.64x` vs `30.65x`: `3,400` vs `15,693` frames), slashes PCIe `12.05x` vs CPU (`252.14` vs `3,037.50 MB`), `30.59x` faster pipeline vs CPU (`1,072.76` vs `32,817.35 ms`), achieving `100.0%` GPU utilization | Exact BT.709 FP64 + `0` multiset sample mismatches | Requires lookahead shuffle buffer spanning $\ge 1$ batch so requests hitting the same `(video_id, gop_id)` coalesce |
| **`CPU-FFmpeg-PCIe-SyncLoader`** | `[NOT PROMISING]` | `3,037.50 MB` raw RGB24 PCIe traffic (`12.05x` worse), `32,817.35 ms` pipeline (`30.59x` slower), starving GPU to `3.4%` utilization | Exact, severely I/O & CPU-bound | CPU decode ceiling + uncompressed RGB24 PCIe H2D transfer |
| **`Naive-RandomSeek-PerFrame-NVDEC`** | `[NOT PROMISING]` | `30.65x` decode amplification (`15,693` frames for `512` requested), `4,951.42 ms` pipeline (`4.62x` slower), starving GPU to `22.2%` utilization | Exact, NVDEC-saturated | Independent random seeks re-decode the same I-frame + P/B prefix repeatedly |
| **`Unpooled-PerClip-CudaMalloc-NVDEC`** | `[NOT PROMISING]` | `512` dynamic `cudaMalloc`/`cudaFree` syncs add `179.20 ms` stall (`1,251.96` vs `1,072.76 ms`), dropping GPU util from `100.0%` to `87.9%` | Exact, allocator-stalled | Per-clip GPU surface allocation triggers host-device synchronization |

## Reusable Verified Primitives (For Other Problems)
- **`NVDEC-RingPool-BT709Fused` (`simulator.py:nv12_to_rgb_bt709_fused_gpu`, Lean Theorems 5–7):** Zero-allocation GPU NV12 tensor ring pool + fused BT.709 NV12->RGB kernel (`0.00e+00` FP64 parity, `0` `cudaMalloc` calls, `2x` smaller surface footprint than RGB24).
- **`GOP-SharedPrefix-Coalescer` (`simulator.py:schedule_gop_coalesced`, Lean Theorems 1–4, 9):** Exact multiset-preserving `(video_id, gop_id)` ascending-PTS scheduler capping per-GOP decode cost at $r_{\max} + 1 \le G$ (`4.62x` decode amplification reduction).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `CPU-FFmpeg-PCIe-SyncLoader` — decode H.264/HEVC on 16 CPU threads and copy raw RGB24 tensors over PCIe Gen4.
  - **`breaks_at`:** At 1080p (`6.22 MB` raw RGB24/frame) with `GOP=60` random access, CPU decoding + `3,037.50 MB` PCIe traffic takes `32,817.35 ms` against a `1,100 ms` GPU step, collapsing GPU utilization to `3.4%`.
  - **`salvage`:** Reference BT.709 color matrix and GOP bitstream indexing transfer directly to on-GPU NVDEC.
  - **`closeness`:** Only viable for low-res (`<= 224x224`) pre-extracted JPEG/WebDataset frame caches where no inter-frame video codec is involved.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Naive-RandomSeek-PerFrame-NVDEC` — offload decoding to NVDEC hardware engines while preserving naive per-frame random seeks.
  - **`breaks_at`:** Every random offset $r \in [0, 59]$ decodes $r+1$ frames from the I-frame (`30.65x` average decode amplification, `15,693` decoded frames), saturating multi-engine NVDEC (`4,951.42 ms`) and capping GPU utilization at `22.2%`.
  - **`salvage`:** Wrapping the exact same NVDEC zero-copy decode path in `GOP-SharedPrefix-Coalescer` cuts decoded frames `4.62x` (`3,400`) and restores `100.0%` GPU utilization.
  - **`closeness`:** Only acceptable on All-Intra (I-frame-only, $G=1$) video datasets, which bloat storage footprint `5-10x`.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Unpooled-PerClip-CudaMalloc-NVDEC` — allocate/free GPU frame buffers dynamically via `cudaMalloc`/`cudaFree` per decoded frame.
  - **`breaks_at`:** `512` dynamic allocator syncs add `179.20 ms` (`1,251.96 ms > 1,100 ms` GPU compute budget), pushing the pipeline past the zero-stall threshold and dropping GPU utilization from `100.0%` to `87.9%`.
  - **`salvage`:** Replacing dynamic allocations with a fixed-capacity circular ring pool (`(head + step) % cap`, Lean Theorem 7) eliminates all `512` sync stalls.
  - **`closeness`:** Mitigable via `cudaMallocAsync` stream-ordered memory pools, which functionally replicate the pre-allocated ring pool.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `GOP-Coalesced-Keyframe-Scheduler` with `RaggedCuSeqlens-BFD-Packer` (`highres-anyres-vit-tile-packing/`) for end-to-end zero-copy 4K video-VLM training at `>98%` GPU utilization.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.8 / 6.6:** `[Empirical Note — Promising]` `NVDEC-ZeroCopy-RingPool` + `GOP-Coalesced-Keyframe-Scheduler` (`video-codec-hw-nvdec-zero-copy/`, 9 Lean 4.36.0 core theorems) achieve `0.00e+00` BT.709 FP64 parity, `0` multiset mismatches, `4.62x` lower decode amplification (`6.64x` vs `30.65x`), `12.05x` lower PCIe transfer vs CPU raw RGB24, `30.59x` faster decode pipeline, and `100.0%` steady-state GPU utilization.
- **Section 4.8 / 6.6:** `[Empirical Note — Not Promising / Falsified]` CPU FFmpeg + raw RGB24 PCIe (`3.4%` GPU util), uncoalesced random-seek NVDEC (`30.65x` decode amplification, `22.2%` GPU util), and unpooled per-clip `cudaMalloc` (`87.9%` GPU util) are falsified.
