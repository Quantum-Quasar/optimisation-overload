# `linear-attn-mamba3-chunk-ssd/` — Chunked SSD / Mamba-3 & Gated DeltaNet Fused Tensor Core Kernels at 1M+ Context

## Problem Statement
Modern linear-attention and state-space sequence models (Mamba-2/3 State-Space Duality, Gated DeltaNet) promise $O(L)$ prefill and $O(1)$ decode state, yet face three critical failure walls at 1M+ context:
1. **1M-Context Numerical Drift:** Unreset global cumulative log-decays $g_t = \sum_{s=1}^t \log a_s$ reach $-5.7 \times 10^4$, destroying FP32/BF16 intra-chunk decay precision via catastrophic cancellation.
2. **Sequential Scan Bandwidth Wall:** Token-by-token recurrent scans stall at `0.50 FLOP/B` (`0.18%` MFU on B200), wasting >99% of Tensor Core FLOPs.
3. **Pure-SSM Recall vs Full-Softmax OOM Dilemma:** Pure SSMs fail dense associative recall once $K > d_{\text{state}}$, while 100% full-softmax attention OOMs single-GPU HBM (`320.00 GiB` KV at 1M context on 70B-GQA8).

## Implemented Pathways & Baselines
- **`LogStabilized-ChunkSSD-WY` (`[PROMISING]`):** Per-chunk local log-decay resetting SSD + fused Householder-WY block-triangular Gated DeltaNet formulation turning intra-chunk and inter-chunk updates into BLAS-3 Tensor Core GEMMs (`Q = 64–128`, `64.0 KB` WY SRAM).
- **`HybridAlloc-OptKV` (`[PROMISING]`):** Constrained interleaved Softmax-SSM layer allocator (1:7 and 1:15 ratios) preserving `100.0%` associative recall while cutting 1M-context KV memory `7.97x–15.88x`.
- **`GlobalCumsum-FP32-SSD` (`[NOT PROMISING]`):** Unreset global cumulative log-decay in FP32/BF16 (falsified via 1M-context cancellation).
- **`Unchunked-SeqScan-Recurrence` (`[NOT PROMISING]`):** Token-by-token sequential scan (falsified via B200/H100 roofline).
- **`PureSSM-NoSoftmax-Recall` (`[NOT PROMISING]`):** 100% pure SSM/DeltaNet with zero softmax layers (falsified via MQAR rank bottleneck).
- **`Uniform-FullSoftmax-1M` (`[NOT PROMISING]`):** 100% dense softmax at 1M context (falsified via 192 GB B200 OOM wall).

## Headline Verified Metrics
| Metric | Result | Verification Gate |
| :--- | :--- | :--- |
| Chunk-Local SSD FP64 Parity (`L=512, Q=64`) | `2.442e-15` max output & state err | `< 1e-13` PASS |
| Fused Chunk-WY Gated DeltaNet FP64 Parity (`L=256, Q=64`) | `1.998e-15` out / `3.109e-15` state err | `< 1e-13` PASS |
| 1M-Context Log-Decay `L_mat` Error (Chunk-Local FP32 vs Global FP32 / BF16) | `3.235e-7` vs `5.970e-3` (`18,454x` worse) / `0.965` (BF16 collapse) | `> 1,000x` reduction PASS |
| B200 1M Prefill Roofline (`Q=128`, 1 layer) | `6.44 ms` (`85.33 FLOP/B`, `30.34%` MFU) vs `549.76 ms` SeqScan (`85.33x` speedup) | `> 60x` speedup PASS |
| H100 1M Prefill Roofline (`Q=128`, 1 layer) | `15.38 ms` vs `1,312.85 ms` SeqScan (`85.33x` speedup) | `> 60x` speedup PASS |
| MQAR Recall (`d_state=64`, `K=256` needles) | `100.0%` (`HybridAlloc-OptKV`) vs `25.8%` (`PureSSM`) | Exact recovery PASS |
| 1M-Context 70B-GQA8 Memory (B200 192 GB) | `40.14 GiB` (`1:7`, `7.97x` smaller) / `20.15 GiB` (`1:15`, `15.88x`) vs `320.00 GiB` FullSoftmax (OOM) | Fits 1x B200 PASS |
| Machine-Checked Lean 4.36.0 Proofs (`proofs.lean`) | 10 core theorems + 1 witness, `0 sorry`, `0 custom axioms` | `/usr/bin/lean` exit `0` |

## Reproduction Commands
```bash
/usr/bin/lean linear-attn-mamba3-chunk-ssd/proofs.lean
python3 linear-attn-mamba3-chunk-ssd/verify.py
pytest -q linear-attn-mamba3-chunk-ssd/
```
