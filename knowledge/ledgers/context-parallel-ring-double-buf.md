# Ledger: Double-Buffered Asynchronous Ring-Attention Context Parallelism
- **Directory:** `context-parallel-ring-double-buf/`
- **Audit Section(s):** `Wave 53 — Double-Buffered Asynchronous Ring-Attention Context Parallelism`
- **Verification Contract:** `python3 context-parallel-ring-double-buf/verify.py` (`PASS`)
- **Last Updated:** Wave 53 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`DB-ZigZag-RingAttn`** (Double-Buffered Zig-Zag Striped Causal Ring-Attention) | `[PROMISING]` | **`3216.857 ms`** 32-layer step (**`100.0%`** IB latency hidden; **`1.20x`** vs F1, **`1.94x`** vs F2), `4.23e-16` FP64 relL2 | **Yes** (`<1e-13` FP64 parity; 10 Lean 4 theorems) | Breaks at ultra-short per-rank context (`S/P <= 512` tokens) where IB comm exceeds attention compute |
| **`Adaptive-Chunk-RingCP`** (Adaptive Sub-Chunk Micro-Pipelined Double-Buffer Ring-Attention) | `[PROMISING]` | **`3216.857 ms`** step (**`100.0%`** IB hidden) with **`16.0x`** smaller KV staging buffer (`8.00 MB` vs `128.00 MB` at `C*=16`), `4.37e-16` FP64 relL2 | **Yes** (`<1e-13` FP64 parity; exact online-softmax associativity) | Breaks at extreme sub-chunking (`C > 64`) where per-chunk `18 us` RDMA doorbell latency exceeds sub-chunk compute |
| **`SingleBuf-Sync-RingAttn`** (F1) | `[NOT PROMISING]` | `3869.742 ms` step (`0.0%` overlap, `+652.885 ms` exposed IB stall; `1.20x` slower than C1/C2) | Yes | Single KV buffer forces blocking SendRecv serialization (`single_buffer_ring_layer_penalty`) |
| **`Naive-Contiguous-Causal-Ring`** (F2) | `[NOT PROMISING]` | `6232.660 ms` step (`31/16 = 1.94x` causal imbalance on Rank 15; `1.94x` slower than C1/C2) | Yes | Contiguous blocks leave Rank 0 nearly idle while Rank 15 computes `2P-1` half-blocks (`contiguous_causal_imbalance_strict`) |

## Reusable Verified Primitives (For Other Problems)
- **`ring_zigzag_online_softmax_fp64` (`context-parallel-ring-double-buf/simulator.py`)**: Exact FP64 sub-chunked zig-zag causal Ring-Attention reference verifying `<1e-13` parity and `1.00x` causal load balance across arbitrary `(P, C)`.
- **`zigzag_stripe_pair_constant` & `double_buffer_ring_layer_bound` (`context-parallel-ring-double-buf/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs of exact causal load balance and zero-overhead inter-node IB hiding.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Single-buffered synchronous Ring-Attention (`SingleBuf-Sync-RingAttn`) reusing one KV staging buffer across all `P-1` inter-node hops.
  - **`breaks_at`:** `P=16` inter-node IB NDR (`50 GB/s`, `18 us` RTT) at `S=262,144` tokens; serializes `652.885 ms` of pure IB transfer across 32 layers (`3869.742 ms` vs `3216.857 ms`, `1.20x` slowdown).
  - **`salvage`:** The online-softmax block accumulation kernel is bit-identical and reusable once paired with dual `KV_curr`/`KV_next` ping-pong buffers.
  - **`closeness`:** Acceptable only when inter-node bandwidth is `>10x` higher than compute-to-KV ratio (e.g., intra-node NVLink-5 at `900 GB/s` with `>1M` tokens).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Contiguous causal sequence partitioning across CP ranks (`Naive-Contiguous-Causal-Ring`), even with asynchronous double-buffering enabled.
  - **`breaks_at`:** Any causal attention workload with `P >= 2`; at `P=16`, Rank 15 executes `31` half-blocks vs `16` ideal (`1.9375x` imbalance), inflating 32-layer step time to `6232.660 ms` (`1.94x` slower than zig-zag).
  - **`salvage`:** Contiguous partitioning remains optimal strictly for bidirectional (non-causal) encoder/diffusion attention where all blocks have equal compute.
  - **`closeness`:** Works for causal attention only when combined with zig-zag `(r, 2P-1-r)` striped pairing or dynamic load-balanced ring scheduling.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Adaptive-Chunk-RingCP` with `tensor-parallel-async-gemm-rs/` to overlap inter-node CP KV rings with intra-node NVLink-5 TP AllGather/ReduceScatter.
- [ ] Extend adaptive sub-chunk sizing to variable-length packed sequences with document-boundary causal masks.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 53 (Double-Buffered Asynchronous Ring-Attention CP):** `[Empirical Note — Promising]` `DB-ZigZag-RingAttn` + `Adaptive-Chunk-RingCP` hides 100.0% of inter-node IB NDR latency (`3216.857 ms` 32-layer 256K step; `1.20x` vs single-buf sync, `1.94x` vs contiguous causal), reduces KV staging memory `16.0x` (`8.00 MB` vs `128.00 MB`), and maintains `<5e-16` FP64 parity (10 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Single-buffer sync exposes `652.885 ms` of IB stalls, and contiguous causal partitioning suffers a `1.94x` straggler imbalance.
