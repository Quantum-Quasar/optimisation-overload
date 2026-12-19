# `checkpoint-delta-compress-async`

**Bitwise XOR + Exponent-Plane Delta-Compressed Asynchronous GPU-to-NVMe Checkpointing**

## Problem Statement
Frequent LLM training checkpoints (e.g., every 50 steps at 70B+ scale, `140 GB` shard group per node) stall training when flushed synchronously to NVMe (`81.43%` goodput), while naive byte-stream compression (raw `zlib`) achieves only `1.08x–1.26x` on floating-point tensors because high-entropy mantissa bytes break LZ77 matches.

## Pathways & Headline Quantitative Results (131,072-Param Real Bit-Exact Codec + 140 GB/Node NVMe Pipeline)

| Pathway | Verdict | Compression / I/O Reduction | Bit Mismatches | Training Goodput | Worst-Case Recovery |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Algo 1: `XorExpPlane-Lossless-Delta`** | `[PROMISING]` | **`10.789x`** BF16 / **`2.033x`** FP32 (`99.93%` zero exp plane) | **`0`** (bit-exact) | — | — |
| **Algo 2: `AsyncDoubleBuf-DeltaPipeline` ($K=8$)** | `[PROMISING]` | **`4.852x`** amortized NVMe I/O (`140.0 -> 28.85 GB`) | **`0`** | **`99.58%`** | **`32.98 s`** |
| **F1: `Raw-Full-Zlib-Checkpoint`** | `[NOT PROMISING]` | `1.258x` BF16 / `1.078x` FP32 | `0` | — | — |
| **F2: `Sync-Uncompressed-NVMe-Dump`** | `[NOT PROMISING]` | `1.000x` (`140.0 GB`) | `0` | **`81.43%`** (`22.80 s` stall) | `20.00 s` |
| **F3: `Unbounded-Delta-Chain-NoKeyframe` ($K=100$)** | `[NOT PROMISING]` | `9.78x` I/O | `0` | `99.58%` | **`203.53 s`** (`6.17x` blowup) |

## Reproduction
```bash
/usr/bin/lean checkpoint-delta-compress-async/proofs.lean
python3 checkpoint-delta-compress-async/verify.py
pytest -q checkpoint-delta-compress-async/
```
