# Live KV-Cache Migration across Autoscaled Replicas (`kv-cache-migration-live-autoscal`)

**Wave 76 — Inference Serving, Caching & Scheduling**

## Problem Statement
Autoscaling LLM serving replicas down (or rebalancing load) with active 4k–48k decode requests forces an ugly trade-off under naive policies: aborting and recomputing causes >780 ms stalls, stop-the-world KV copying freezes generation for >175 ms, and drain-only waiting blocks scale-down for >27 seconds.

## Pathways Tested
1. **`Live-PreCopy-Delta-Migration` (Novel 1):** Iterative async RDMA pre-copy while source continues decoding, with atomic sub-ms cutover once dirty delta <= 4 tokens.
2. **`Bandwidth-Paced-Hybrid-PreCopy` (Novel 2):** Paces RDMA migration bandwidth to guarantee 0 co-located decode ITL SLO violations + routes tiny-KV (`<= 1024`) requests to fast recompute.
3. **D1 `Abort-And-Recompute`:** Aborts all 12 in-flight requests and replays full context on target.
4. **D2 `Stop-The-World-KV-Copy`:** Pauses decode completely during full KV RDMA copy.
5. **D3 `Drain-Only-No-Migration`:** Waits for all in-flight decodes to naturally reach EOS.

## Headline Quantitative Results (`H100-400G-RDMA-70B-FP8`, 12 In-Flight Requests)
| Policy | Aborts | p99 Cutover Pause | Co-Located ITL (Viol) | Replica Drain Time | RDMA Transferred | Max FP64 KV Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Live-PreCopy-Delta-Migration`** | **0** | **0.26 ms** | 43.5 ms (12) | **821.6 ms** | 36.84 GB | `0.0e+00` |
| **`Bandwidth-Paced-Hybrid-PreCopy`** | **0** | **8.63 ms** | **37.5 ms (0)** | **1,235.3 ms** | **36.59 GB** | `0.0e+00` |
| D1 `Abort-And-Recompute` | 12 | 783.69 ms | 34.0 ms (0) | 3,087.2 ms | 0.00 GB | `0.0e+00` |
| D2 `Stop-The-World-KV-Copy` | 0 | 175.93 ms | 43.5 ms (12) | 821.4 ms | 36.83 GB | `0.0e+00` |
| D3 `Drain-Only-No-Migration` | 0 | 0.00 ms | 34.0 ms (0) | 27,927.3 ms | 0.00 GB | `0.0e+00` |

## Reproduction
```bash
/usr/bin/lean kv-cache-migration-live-autoscal/proofs.lean
python3 kv-cache-migration-live-autoscal/verify.py
pytest -q kv-cache-migration-live-autoscal/
```
