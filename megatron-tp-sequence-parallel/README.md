# Megatron TP + Sequence Parallelism: Activation Memory Reduction & ReduceScatter Overlap

## Problem Statement
Standard Megatron-LM Tensor Parallelism (TP) shards Attention/MLP weights across $T$ NVLink ranks, but replicates LayerNorm, Dropout, and residual activations ($10 b s h$ bytes/layer) on every GPU. At `16K–32K` sequence lengths, replicated non-TP activations inflate HBM by `1.88x–3.06x`, causing OOM even before weights saturate HBM.

## Pathways Tested
- **Novel A1 (`Megatron-SP-Sharded-Activations`)**: Replaces each TP AllReduce with a ReduceScatter + AllGather pair (`1.00x` exact comm volume, `0%` extra FLOPs), cutting non-TP activations by exact `T` (`4x–8x`) and total activations by `1.88x–3.06x` with exact FP64 forward/backward parity (`6.66e-16` fwd, `7.11e-15` grad).
- **Novel A2 (`Async-Chunked-RS-GEMM-Overlap`)**: Splits GEMM and ReduceScatter/AllGather into `K=4` micro-chunks on concurrent SM/NVLink streams, hiding `74.0%–74.8%` of exposed collective latency (`3.84x–3.98x` less exposed comm than blocking SP) and speeding up step time by `1.12x–1.24x` vs D1/D2 and `1.52x–1.70x` vs D3.
- **Dead End D1 (`Standard-TP-Replicated-LN`)**: Replicates LayerNorm/Dropout/Residual activations (`139.59 GB` on 70B-16K vs `45.63 GB` with SP; `3.06x` bloat).
- **Dead End D2 (`Blocking-SP-NoOverlap`)**: Achieves the `3.06x` activation savings but exposes `100%` of ReduceScatter + AllGather on the critical path (`1.12x–1.24x` slower than chunked overlap).
- **Dead End D3 (`Full-Activation-Recompute-Only`)**: Cuts activation memory via full recomputation, paying `+33.3%` extra FLOPs and `1.5x` AllReduce volume (`1.52x–1.70x` slower step time).

## Headline Quantitative Results
| Workload | `A2_AsyncChunkedRS` Step / Total Act / Exposed Comm | `D1_StandardTP` Total Act (Bloat) | `D2_BlockingSP` Step / Exposed Comm | `D3_FullRecompute` Step (Slowdown) |
| :--- | :--- | :--- | :--- | :--- |
| **Llama-8B (TP=4, 16K)** | `341.27 ms` / `18.25 GB` / `24.61 ms` | `34.36 GB` (`1.88x`) | `411.25 ms` / `94.60 ms` | `562.19 ms` (`1.65x`) |
| **Llama-70B (TP=8, 16K)** | `1722.31 ms` / `45.63 GB` / `139.02 ms` | `139.59 GB` (`3.06x`) | `2127.85 ms` / `544.55 ms` | `2922.13 ms` (`1.70x`) |
| **Frontier-405B (TP=8, 32K)** | `20803.93 ms` / `287.49 GB` / `854.39 ms` | `879.40 GB` (`3.06x`) | `23345.94 ms` / `3396.40 ms` | `31683.40 ms` (`1.52x`) |

## Reproduction
```bash
/usr/bin/lean megatron-tp-sequence-parallel/proofs.lean
python3 megatron-tp-sequence-parallel/verify.py
pytest -q megatron-tp-sequence-parallel/
```
