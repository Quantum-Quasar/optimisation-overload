# `async-checkpoint-pinned-ringbuf`

Lock-free GPU-to-pinned-host SPSC ring-buffer snapshotter + pipelined background NVMe/S3 multipart upload drainer achieving `<200ms` training-step stall with bit-exact SHA-256 durability.

## Pathways Tested
- **Novel Algorithm 1 (`LockFree-Pinned-RingBuf-Snapshotter`)**: Lock-free 4-slot SPSC ring buffer in pinned host DRAM with CUDA event fences (`< 200 ms` critical-path stall, `0` overflows).
- **Novel Algorithm 2 (`Pipelined-NVMe-S3-Multipart-Drainer`)**: Concurrent NVMe stripe + S3 multipart drainer cutting total durability latency below sequential draining while keeping stall `< 200 ms`.
- **Dead End D1 (`Sync-GPU-to-Storage-Checkpoint`)**: Synchronous GPU->Host->NVMe->S3 stall (`>= 15x` higher training stall).
- **Dead End D2 (`Pageable-Host-Malloc-Async`)**: Pageable host RAM forcing synchronous CUDA driver bounce-buffer copies (`>= 4.0x` higher stall).
- **Dead End D3 (`SingleSlot-Blocking-Backpressure`)**: 1-slot buffer blocking training under bursty checkpoint triggers (`>= 6.0x` higher stall).

## Reproduction
```bash
python3 async-checkpoint-pinned-ringbuf/verify.py
pytest -q async-checkpoint-pinned-ringbuf/
/usr/bin/lean async-checkpoint-pinned-ringbuf/proofs.lean
```
