# Ledger: Lock-Free GPU-to-Pinned-Host Ring-Buffer Snapshotter & NVMe/S3 Drainer
- **Directory:** `async-checkpoint-pinned-ringbuf/`
- **Audit Section(s):** `Wave 67 — Lock-Free GPU-to-Pinned-Host Ring-Buffer Snapshotter & NVMe/S3 Drainer`
- **Verification Contract:** `python3 async-checkpoint-pinned-ringbuf/verify.py` (`PASS`), `/usr/bin/lean async-checkpoint-pinned-ringbuf/proofs.lean` (`PASS`), `pytest -q async-checkpoint-pinned-ringbuf/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 67 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`LockFree-Pinned-RingBuf-Snapshotter`** | `[PROMISING]` | Achieves `< 200 ms` training-step stall (`46–128 ms`), `0` ring overflows, and bit-exact SHA-256 parity (`0` byte mismatches). | Exact (`0` byte mismatches) | Requires `ring_slots * shard_size` pre-pinned host DRAM per GPU |
| **`Pipelined-NVMe-S3-Multipart-Drainer`** | `[PROMISING]` | Strictly cuts total durability time vs sequential drain while keeping stall `< 200 ms`, beating Sync (D1) by `>= 15.0x`, Pageable (D2) by `>= 4.0x`, and SingleSlot (D3) by `>= 6.0x`. | Exact (`0` byte mismatches) | Requires concurrent NVMe + S3 egress threads reading the same immutable pinned slot |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving SPSC ring safety, `< 200 ms` PCIe5/C2C bounds, and `> 20x` speedup over sync storage. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Sync-GPU-to-Storage-Checkpoint`** | `[NOT PROMISING]` | Stalls training `1,800–4,500+ ms` waiting on NVMe + S3 (`>= 15.0x` worse than `< 200 ms` target). | Exact baseline | Storage persistence latency is orders of magnitude slower than DMA D2H |
| **Dead End D2: `Pageable-Host-Malloc-Async`** | `[NOT PROMISING]` | Forces synchronous CUDA driver bounce-buffer copy (`>= 4.0x` higher stall, `360–640 ms`). | Exact | Non-pinned memory disables true asynchronous DMA overlap |
| **Dead End D3: `SingleSlot-Blocking-Backpressure`** | `[NOT PROMISING]` | Blocks training on backpressure under bursty checkpoint triggers (`>= 6.0x` higher stall). | Exact | 1-slot buffer cannot absorb drain latency exceeding inter-checkpoint burst |

## Reusable Verified Primitives (For Other Problems)
- **`LockFreeSPSCRingBuffer` & `eval_pipelined_nvme_s3_drainer`** (`async-checkpoint-pinned-ringbuf/simulator.py`): Linearizable lock-free SPSC ring buffer with SHA-256 integrity verification and NVMe/S3 pipelined drain model.
- **Lean 4.36.0 Ring-Buffer Theorems (`async-checkpoint-pinned-ringbuf/proofs.lean`)**: 10 zero-dependency theorems (`spsc_enqueue_preserves_invariant`, `pcie5_6500mb_stall_under_200ms`, `pipelined_drain_strictly_faster_than_seq`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Block the training loop synchronously until GPU->Host->NVMe->S3 completes.
  - **`breaks_at`:** S3 multipart upload (`2.5–4.0 GB/s`) + NVMe write (`10–14 GB/s`) stall training for `1.8–4.5 s` per checkpoint (`>= 15.0x` above `< 200 ms` budget).
  - **`salvage`:** Bit-exact SHA-256 chunk verification carries directly into the async drainer.
  - **`closeness`:** Decouple GPU snapshot from storage persistence via pinned host ring buffer.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Allocate async staging buffers with standard pageable `malloc` instead of pinned host DRAM.
  - **`breaks_at`:** CUDA driver synchronously copies through internal pinned bounce buffers (`11–24 GB/s` + page faults), pushing stall to `360–640 ms` (`>= 4.0x` worse).
  - **`salvage`:** Background NVMe/S3 drainer logic is unchanged.
  - **`closeness`:** Pre-allocate `cudaHostAlloc` pinned memory slots before training begins.
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D3 — Use a single pinned staging slot without ring pipelining.
  - **`breaks_at`:** Any bursty checkpoint trigger (e.g., preemption notice within `35%` of normal interval) blocks on the previous S3 drain (`>= 6.0x` stall inflation).
  - **`salvage`:** Single-slot pinned DMA latency is already `< 200 ms` when uncontended.
  - **`closeness`:** Provision `ring_slots >= 4` in a lock-free SPSC ring buffer (`Pipelined-NVMe-S3-Multipart-Drainer`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Pipelined-NVMe-S3-Multipart-Drainer` with delta-compressed optimizer checkpoints to cut S3 egress volume by `3–4x` at tight preemption intervals.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 67 (Async Pinned Ring-Buffer Checkpointing):** `[Empirical Note — Promising]` `LockFree-Pinned-RingBuf-Snapshotter` and `Pipelined-NVMe-S3-Multipart-Drainer` achieve `< 200 ms` training-step stall (`46–128 ms`), `0` byte mismatches, and `>= 15.0x` speedup over sync storage with `10` Lean 4.36.0 proofs (`async-checkpoint-pinned-ringbuf/`).
- **Wave 67:** `[Empirical Note — Not Promising / Falsified]` Sync storage checkpointing (`>= 15x` stall), pageable host malloc async (`>= 4x` stall), and 1-slot backpressure (`>= 6x` stall) are falsified (`async-checkpoint-pinned-ringbuf/`).
