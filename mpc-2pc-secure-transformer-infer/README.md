# 2PC Beaver-Triple & Garbled-Circuit Hybrid Private Transformer Inference

## Problem Statement
Two-party secure Transformer inference (Client holds private prompt $X$, Server holds private weights $W$ over $\mathbb{Z}_{2^{64}}$) faces a dual WAN bottleneck:
1. **Round-trip latency wall**: Depth-$O(\log \ell)$ boolean GMW protocols for ReLU, GELU, Softmax, and LayerNorm incur hundreds of sequential WAN RTTs.
2. **Online bandwidth wall**: Scalar Beaver triples inflate linear-layer communication by $O(d)$, while Garbled-Circuit matrix multiplication explodes into terabytes.

## Pathways Tested
- **Novel Algorithm 1 (`BatchedMatrixBeaverHybrid2PC`)**: Exact $\mathbb{Z}_{2^{64}}$ Matrix Beaver Triple linear layers with fused QKV input-mask reuse (`E = X - A` opened once across Q/K/V in 1 round, `3.0x` input-opening savings) combined with constant-round (2-round) Half-Gates Garbled-Circuit ReLU and 2-round FSS spline Softmax/LayerNorm.
- **Novel Algorithm 2 (`WANRoundCoalescingScheduler`)**: Graph-level protocol compiler minimizing $T = R \cdot \text{RTT} + \text{Bytes} / \text{BW}$ across 12-layer Transformers (`seq=64, d=256, RTT=40ms, BW=200Mbps`).
- **F1 (`PureGMWBooleanTransformer`)**: Depth-$O(\log \ell)$ GMW boolean circuits for nonlinearities + unfused QKV.
- **F2 (`ScalarBeaverUnfusedMatmul`)**: Elementwise scalar Beaver triples without matrix packing.
- **F3 (`PureGarbledCircuitMatmul`)**: Evaluating linear matrix multiplications inside Yao Half-Gates Garbled Circuits.

## Headline Quantitative Results (12-Layer Transformer, `seq=64, d=256`, WAN `40ms / 200Mbps`)
| Pathway | Online Rounds | Online Comm | Total WAN Latency | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1 + 2: `BatchedMatrixBeaverHybrid2PC`** | **132** (`5.73x` fewer vs F1) | **196.61 MB** (`98.4x` less vs F2) | **13,144.3 ms** (`3.21x` vs F1, `59.4x` vs F2) | `[PROMISING]` |
| **F1: `PureGMWBooleanTransformer`** | 756 | 297.27 MB | 42,130.9 ms | `[NOT PROMISING]` |
| **F2: `ScalarBeaverUnfusedMatmul`** | 156 | 19,347.0 MB | 780,120.5 ms | `[NOT PROMISING]` |
| **F3: `PureGarbledCircuitMatmul`** | 96 | 158,329.7 GB | 6.33e9 ms | `[NOT PROMISING]` |

Exact cryptographic parity: `0` $\mathbb{Z}_{2^{64}}$ ring mismatches across fused QKV Beaver matmul and GC ReLU; `2.08e-5` FP64 relative L2 error.

## Reproduction Commands
```bash
/usr/bin/lean mpc-2pc-secure-transformer-infer/proofs.lean
python3 mpc-2pc-secure-transformer-infer/verify.py
pytest -q mpc-2pc-secure-transformer-infer/
```
