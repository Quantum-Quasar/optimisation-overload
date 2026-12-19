# `video-codec-hw-nvdec-zero-copy`

Zero-copy NVDEC hardware video decoding directly into GPU tensor memory with temporal-keyframe GOP-aware dataloader scheduling.

## Problem Statement
Video VLM/DiT dataloaders using CPU FFmpeg decoding + raw RGB24 PCIe transfers starve GPUs to `3.4%` utilization (`32,817 ms` pipeline vs `1,100 ms` GPU compute). Even with NVDEC hardware engines, uncoalesced random-access seeks across `GOP=60` streams suffer `30.65x` decode amplification (`15,693` decoded frames for `512` requested), starving the GPU to `22.2%` utilization.

## Pathways & Headline Results (`seed=42`, 1080p H.264/HEVC, `GOP=60`, `80x` compression, `512` requests, `1,100 ms` GPU step)

| Pathway | Verdict | Decoded Frames (Amp) | PCIe Transfer | `cudaMalloc` | Pipeline Time | GPU Util |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`NVDEC-ZeroCopy-RingPool`** | `[PROMISING]` | `11,461` (`22.38x`) | `849.92 MB` | `0` | `3,616.15 ms` | `30.4%` |
| **`GOP-Coalesced-Keyframe-Scheduler`** | `[PROMISING]` | `3,400` (`6.64x`) | `252.14 MB` | `0` | `1,072.76 ms` | `100.0%` |
| **`CPU-FFmpeg-PCIe-SyncLoader`** | `[NOT PROMISING]` | `15,693` (`30.65x`) | `3,037.50 MB` | `512` | `32,817.35 ms` | `3.4%` |
| **`Naive-RandomSeek-PerFrame-NVDEC`** | `[NOT PROMISING]` | `15,693` (`30.65x`) | `1,163.76 MB` | `0` | `4,951.42 ms` | `22.2%` |
| **`Unpooled-PerClip-CudaMalloc-NVDEC`** | `[NOT PROMISING]` | `3,400` (`6.64x`) | `252.14 MB` | `512` | `1,251.96 ms` | `87.9%` |

- **Exactness:** `0.00e+00` FP64 BT.709 NV12->RGB relative $L_2$ parity, `0` ring-pool OOB accesses, `0` multiset sample mismatches.
- **Formal Verification:** 9 theorems in `proofs.lean` checked in pure Lean 4.36.0 core (`Init`-only, 0 `sorry`).

## Reproduction
```bash
/usr/bin/lean video-codec-hw-nvdec-zero-copy/proofs.lean
python3 video-codec-hw-nvdec-zero-copy/verify.py
pytest -q video-codec-hw-nvdec-zero-copy/
```
