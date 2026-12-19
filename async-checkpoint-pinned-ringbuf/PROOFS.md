# Mathematical Proofs: `async-checkpoint-pinned-ringbuf`

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Lock-Free SPSC Ring-Buffer Safety
With monotone producer index `tail` and consumer index `head` over capacity $C \ge 2$, the invariant $0 \le \text{tail} - \text{head} \le C$ is preserved by both `try_enqueue` (`spsc_enqueue_preserves_invariant`) and `try_dequeue` (`spsc_dequeue_preserves_invariant`), guaranteeing zero overwrites and exact occupancy conservation (`spsc_enqueue_dequeue_conservation`).

## 2. Sub-200ms Critical-Path Training Stall
Over PCIe Gen5 pinned DMA ($52\text{ GB/s}$), a $6.5\text{ GB}$ per-rank 70B shard transfers in $125\text{ ms} + 2\text{ ms} < 200\text{ ms}$ (`pcie5_6500mb_stall_under_200ms`); over Grace-Blackwell NVLink-C2C ($320\text{ GB/s}$), a $14\text{ GB}$ shard transfers in $< 50\text{ ms}$ (`c2c_14gb_stall_under_50ms`).

## 3. Pipelined Durability & Dead-End Separation
Concurrent NVMe + S3 multipart draining achieves $\max(T_{\text{nvme}}, T_{\text{s3}}) < T_{\text{nvme}} + T_{\text{s3}}$ (`pipelined_drain_strictly_faster_than_seq`), while a 4-slot ring absorbs $4\times$ longer drain bursts than a 1-slot buffer (`four_slot_ring_absorbs_4x_drain`), beating synchronous checkpointing by $>20\times$ (`sync_stall_exceeds_async_20x`) and pageable host memory by $>4\times$ (`pinned_bw_exceeds_pageable_4x`).
