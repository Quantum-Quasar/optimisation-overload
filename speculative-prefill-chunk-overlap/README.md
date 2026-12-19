# `speculative-prefill-chunk-overlap/`

Overlapped speculative-drafting + chunked-prefill stall-free pipeline for mixed long-context (16K–24K token) prefill and interactive chat serving under strict ITL SLO (`35.0 ms`).

## Problem Statement
Mixed LLM serving workloads suffer severe interference between long-context prefills and latency-sensitive interactive chats:
- **Non-chunked prefill-first (`PrefillFirst-NonChunked-FCFS`)** stalls active chats for entire 16K–24K prefills (`379.64 ms` p99 ITL).
- **Oversized fixed chunking without speculation (`FixedLargeChunk-NoSpec`)** violates the 35 ms ITL SLO on `49.0%` of decode steps (`74.96 ms` p99 ITL) and runs at `24.3 tok/s` per user.
- **Serialized speculative decoding + large chunks (`NaiveSpec-SerializedLargeChunk`)** pays `target_ms + draft_ms` sequentially, violating SLO on `57.9%` of steps (`84.34 ms` p99 ITL).

## Novel Algorithms
1. **`StallFree-SpecChunk-Overlap`**: Pairs an SLO-safe `900`-token prefill chunk with overlapped $K=4$ speculative drafting on an auxiliary stream, achieving **`0.0%` ITL SLO violations**, **`30.50 ms` p99 ITL**, and **`98.6 tok/s` per-user decode speed** (`4.06x` vs `FixedLargeChunk-NoSpec`).
2. **`Adaptive-TokenBudget-Piggyback`**: Dynamically computes the maximum SLO-preserving prefill chunk $C_t$ per step from active decode+verify slack while overlapping $K=4$ drafting, keeping **`0.0%` ITL SLO violations** (`34.49 ms` p99 ITL, `11.01x` lower than FCFS), **`83.3 tok/s` per-user decode speed** (`3.43x` vs `FixedLargeChunk-NoSpec`), and reducing mean long-context prefill TTFT by `32.4%` vs static small chunks (`2,469.8 -> 1,670.3 ms`).

## Headline Results (`ITL SLO = 35.0 ms`, 12 Prefills 16K–24K + 24 Chats x 64 tok, Seed 42)
| Policy | Per-User Decode TPS | Mean TPOT | p99 ITL | ITL SLO Violations | Mean Prefill TTFT |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Adaptive-TokenBudget-Piggyback` | **83.3 tok/s** | **12.09 ms** | **34.49 ms** | **0.0%** | **1,670.3 ms** |
| `StallFree-SpecChunk-Overlap` | **98.6 tok/s** | **10.21 ms** | **30.50 ms** | **0.0%** | 2,469.8 ms |
| `PrefillFirst-NonChunked-FCFS` | 22.9 tok/s | 46.41 ms | 379.64 ms | 9.5% | 308.0 ms |
| `FixedLargeChunk-NoSpec` | 24.3 tok/s | 42.83 ms | 74.96 ms | 49.0% | 357.7 ms |
| `NaiveSpec-SerializedLargeChunk` | 49.5 tok/s | 20.36 ms | 84.34 ms | 57.9% | 395.8 ms |

## Reproduction
```bash
/usr/bin/lean speculative-prefill-chunk-overlap/proofs.lean
python3 speculative-prefill-chunk-overlap/verify.py
pytest -q speculative-prefill-chunk-overlap/
```
