# `erasure-coded-rdma-kv-failover/`

**Sub-Millisecond Reed-Solomon Erasure-Coded RDMA KV-Cache Durability & Instant Stateless-Decode Failover Across Disaggregated Serving Pools**

## Problem Statement
In disaggregated Prefill-Decode (PD) inference clusters serving long-context sessions ($8\text{K}$–$128\text{K}$ tokens), losing a single decode node hosting $64$ active sessions either triggers a catastrophic **prefill recomputation storm** (`2.10M` tokens / `18.24 s` tail stall at $32\text{K}$ context) or forces **3x full KV replication** (`200%` extra HBM/DRAM capacity and `8x` higher parity RDMA write traffic).

## Novel Algorithms & Falsified Baselines
- **C1 (`RS-RDMA-StripeKV`, `[PROMISING]`):** Bit-exact Systematic Cauchy Reed-Solomon RS$(8, 2)$ over $\text{GF}(2^8)$ (`0` byte mismatches across all `55` exhaustive 1- and 2-failure patterns) with layer-wise asynchronous one-sided RDMA WRITE pipelining (`1.25x` storage, `0.25x` parity writes, `3.95 us` per-layer parity write completely hidden behind `240 us` decode compute).
- **C2 (`InstantFailover-DecodeRouter`, `[PROMISING]`):** Parallel $k$-way one-sided RDMA READ scatter-gather + layer-0 streaming reconstruction for sub-millisecond decode resume (`0.244 ms` at 8K, `0.833 ms` at 32K) with `0` recomputed prefill tokens.
- **F1 (Stateless Recomputation Failover, `[NOT PROMISING]`):** Dumps `2.10M` tokens onto the prefill pool on a single 32K decode-node failure (`18,236.1 ms`, `21,895.6x` slower).
- **F2 (Naive 3x Full KV Replication, `[NOT PROMISING]`):** Wastes `2.40x` more storage (`3.00x` vs `1.25x`) and `8.00x` more extra RDMA write traffic (`2.00x` vs `0.25x`).
- **F3 (Unpipelined Serial Full-Context RS Rebuild, `[NOT PROMISING]`):** Breaks the `1.0 ms` failover budget at `context >= 128` tokens (`163.10 ms` at 32K, `195.8x` slower).

## Headline Quantitative Results (70B FP8 GQA-8, 80 Layers, 800G RDMA, 64 Sessions/Node)

| Context $L_{\text{ctx}}$ | `InstantFailover` Layer-0 (ms) | Sub-ms? | F3 Serial Rebuild (ms) | Speedup vs F3 | F1 Recompute Storm (ms) | Speedup vs F1 | Recomputed Prefill Tokens (RS vs F1) |
| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | **0.244** | **Yes** | 42.01 | **172.3x** | 4,559.1 | **18,696.8x** | **0** vs 524,288 |
| **32,768** | **0.833** | **Yes** | **163.10** | **195.8x** | **18,236.1** | **21,895.6x** | **0** vs 2,097,152 |
| 65,536 | 1.618* | No* | 324.55 | **200.6x** | 36,472.3 | **22,538.3x** | **0** vs 4,194,304 |
| 131,072 | 3.189* | No* | 647.45 | **203.0x** | 72,944.5 | **22,874.0x** | **0** vs 8,388,608 |

*\*`breaks_at` boundary: Single 800G NIC (`92 GB/s`) layer-0 transfer exceeds `1.0 ms` above ~40K context; dual-rail 1.6T NICs or TP=2 sharding restore `<1.0 ms` at 64K.*

## Exact Reproduction Commands
```bash
/usr/bin/lean erasure-coded-rdma-kv-failover/proofs.lean
python3 erasure-coded-rdma-kv-failover/verify.py
pytest -q erasure-coded-rdma-kv-failover/
```
