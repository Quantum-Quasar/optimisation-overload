# Ledger: Chunked Prefill Token-Budget Sizing for Stall-Free Inter-Token Latency (ITL) SLOs
- **Directory:** `chunked-prefill-stall-free-batch/`
- **Audit Section(s):** `Wave 76 — Chunked Prefill Token-Budget Sizing for Stall-Free Inter-Token Latency (ITL) SLOs`
- **Verification Contract:** `python3 chunked-prefill-stall-free-batch/verify.py` (`PASS`), `/usr/bin/lean chunked-prefill-stall-free-batch/proofs.lean` (`PASS`), `pytest -q chunked-prefill-stall-free-batch/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 76 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`SLO-Bounded-Roofline-Chunker`** | `[PROMISING]` | `0` SLO violations (`p99 ITL = 40.00 ms`), `31,314 tok/s` (`12.0x` vs D2), `941.4 ms` mean TTFT. | Exact (`2.8e-16` FP64) | Dynamic roofline budget adapts chunk size to live decode concurrency |
| **`Adaptive-Piggyback-Chunk-Scheduler`** | `[PROMISING]` | `0` SLO violations (`p99 ITL = 38.50 ms` with `1.5 ms` jitter headroom), `514.0 ms` mean TTFT (`-45.4%` vs FIFO, `38.4x` vs D2). | Exact (`2.8e-16` FP64) | SRPT ordering + jitter-bounded piggybacking minimizes TTFT without stalls |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving token conservation, SLO headroom, weight-load thrashing, and SRPT optimality. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Prefill-Prioritizing-Unchunked`** | `[NOT PROMISING]` | `14` SLO violations (`35.9%`), `p99 ITL = 179.50 ms` (`4.5x` above `40 ms` SLO). | Exact baseline | Monolithic 4k–12k prefills freeze active decode generation |
| **Dead End D2: `Tiny-Fixed-Chunk-64`** | `[NOT PROMISING]` | `TTFT = 19,726.9 ms` (`38.4x` worse than SRPT), throughput collapses to `2,613 tok/s`. | Exact baseline | Memory-bound: reloads 70B weights per 64 tokens far below ridge point |
| **Dead End D3: `Static-Large-Chunk-2048`** | `[NOT PROMISING]` | `46` SLO violations (`92.0%`), `p99 ITL = 54.95 ms`. | Exact baseline | Fixed 2048-token budget overflows SLO when decode batch rises (`B_dec >= 36`) |

## Reusable Verified Primitives (For Other Problems)
- **`solve_max_chunk_for_slo` & `verify_chunked_causal_attention_parity`** (`chunked-prefill-stall-free-batch/simulator.py`): Roofline-calibrated per-step chunk-budget solver and exact FP64 incremental causal-attention parity checker.
- **Lean 4.36.0 Stall-Free Chunking Theorems (`chunked-prefill-stall-free-batch/proofs.lean`)**: 10 zero-dependency theorems (`chunk_sum_conservation`, `weight_read_overhead_scales_with_chunks`, `max_chunk_decreases_with_decode_load`, `srpt_reduces_total_ttft`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Execute full prompts monolithically before resuming decode steps.
  - **`breaks_at`:** Any prompt `>= 2,048` tokens co-scheduled with active decode requests under a `40 ms` ITL SLO (`p99 ITL = 179.50 ms`, `35.9%` violations).
  - **`salvage`:** Monolithic prefill maximizes raw prefill throughput (`46,685 tok/s`) when no decode requests share the GPU (disaggregated prefill nodes).
  - **`closeness`:** Split prefills into roofline-bounded chunks (`SLO-Bounded-Roofline-Chunker`) or disaggregate prefill onto dedicated GPUs.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Use a tiny static chunk size (`C = 64` tokens) to keep ITL minimal.
  - **`breaks_at`:** H100 SXM5 70B serving where HBM weight read (`14 ms`) dominates 64-token compute (`0.74 ms`), collapsing throughput to `2,613 tok/s` and blowing TTFT to `19,726.9 ms` (`38.4x` regression).
  - **`salvage`:** Keeps ITL well below SLO (`28.87 ms` p99).
  - **`closeness`:** Scale chunk size up to the SLO roofline boundary (`SLO-Bounded-Roofline-Chunker`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Use a static large chunk size (`C = 2048` tokens) ignoring active decode batch size.
  - **`breaks_at`:** Decode concurrency `B_dec >= 36` on 70B FP8 (`92.0%` SLO violation rate, `p99 ITL = 54.95 ms`).
  - **`salvage`:** High throughput (`41,022 tok/s`) only when `B_dec <= 8`.
  - **`closeness`:** Recompute `C_max(B_dec, prefix_offset)` dynamically per step (`Adaptive-Piggyback-Chunk-Scheduler`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Adaptive-Piggyback-Chunk-Scheduler` with speculative decoding (`speculative-eagle3-feature-fuse/`) where verification tokens share the same roofline step budget as prefill chunks.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 76 (Chunked Prefill Stall-Free Batching):** `[Empirical Note — Promising]` `SLO-Bounded-Roofline-Chunker` (`0` violations, `31,314 tok/s`) and `Adaptive-Piggyback-Chunk-Scheduler` (`0` violations, `38.50 ms` p99 ITL, `-45.4%` TTFT via SRPT, `2.8e-16` FP64 causal parity) with `10` Lean 4.36.0 proofs (`chunked-prefill-stall-free-batch/`).
- **Wave 76:** `[Empirical Note — Not Promising / Falsified]` `Prefill-Prioritizing-Unchunked` (`179.5 ms` p99 ITL), `Tiny-Fixed-Chunk-64` (`19,726.9 ms` TTFT), and `Static-Large-Chunk-2048` (`92.0%` SLO violations) are falsified (`chunked-prefill-stall-free-batch/`).
