# Chunked Prefill Token-Budget Sizing for Stall-Free ITL SLOs (`chunked-prefill-stall-free-batch`)

**Wave 76 — Inference Serving, Caching & Scheduling**

## Problem Statement
Co-running long prefills (4k–12k tokens) with active decode batches causes severe generation stalls (ITL spikes > 150 ms) if unchunked, while tiny fixed chunks (`C = 64`) starve Tensor Cores and multiply HBM weight loads. Static large chunks (`C = 2048`) ignore fluctuating decode concurrency and still violate ITL SLOs under load.

## Pathways Tested
1. **`SLO-Bounded-Roofline-Chunker` (Novel 1):** Solves per-step max chunk budget `C_max(B_dec, prefix_offset)` against the H100 roofline so fused step latency stays `<= 40 ms`.
2. **`Adaptive-Piggyback-Chunk-Scheduler` (Novel 2):** Combines roofline chunk sizing with 1.5 ms jitter headroom and SRPT (Shortest-Remaining-Prefill-Time) queue ordering.
3. **D1 `Prefill-Prioritizing-Unchunked`:** Monolithic prefill stalls decode (`p99 ITL = 179.5 ms`).
4. **D2 `Tiny-Fixed-Chunk-64`:** Memory-bound weight-load thrashing (`TTFT = 19,726.9 ms`).
5. **D3 `Static-Large-Chunk-2048`:** Concurrency-blind static chunk (`92.0%` ITL SLO violation rate).

## Headline Quantitative Results (`H100-SXM5-70B-FP8`, ITL SLO = 40 ms)
| Policy | Mean TTFT | p99 ITL | SLO Violations | Prefill Throughput | Causal Attn FP64 Err |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`Adaptive-Piggyback-Chunk-Scheduler`** | **514.0 ms** | **38.50 ms** | **0 (0.0%)** | **30,367 tok/s** | `2.8e-16` |
| **`SLO-Bounded-Roofline-Chunker`** | **941.4 ms** | **40.00 ms** | **0 (0.0%)** | **31,314 tok/s** | `2.8e-16` |
| D1 `Prefill-Prioritizing-Unchunked` | 82.0 ms | 179.50 ms | 14 (35.9%) | 46,685 tok/s | `2.8e-16` |
| D2 `Tiny-Fixed-Chunk-64` | 19,726.9 ms | 28.87 ms | 0 (0.0%) | 2,613 tok/s | `2.8e-16` |
| D3 `Static-Large-Chunk-2048` | 396.1 ms | 54.95 ms | 46 (92.0%) | 41,022 tok/s | `2.8e-16` |

## Reproduction
```bash
/usr/bin/lean chunked-prefill-stall-free-batch/proofs.lean
python3 chunked-prefill-stall-free-batch/verify.py
pytest -q chunked-prefill-stall-free-batch/
```
