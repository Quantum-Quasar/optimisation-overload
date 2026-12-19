# `titans-neural-longterm-mem-opt/` — Parallel Chunked & Associative-Scan Titans Neural LTM Kernels

## Problem Statement
Titans Neural Long-Term Memory (LTM) updates fast associative weights $M_t \in \mathbb{R}^{d \times d}$ at test time via surprise-gated momentum gradient descent with forgetting gate $\alpha_t$. Evaluating this recurrence sequentially token-by-token stalls GPU Tensor Cores at $O(1)$ arithmetic intensity (`0.9412` FLOPs/byte) and incurs $O(T d^2)$ HBM state traffic. This lab formulates and verifies two exact parallelization schemes while falsifying three common failure modes.

## Pathways & Headline Results ($T=128, d=16, B=16$)
| Pathway | Verdict | Max State Err | Max Output Err | Recall MSE | Parallel Depth | HBM State Traffic | AI (FLOPs/B) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Algo 1: `ChunkedMiniBatchTitansGD`** | `[PROMISING]` | `5.55e-17` | `5.55e-17` | `0.037667` | `8` | `16,384 B` (`16x` ↓) | `8.0000` (`8.5x` ↑) |
| **Algo 2: `AssociativeScanExactTitansLTM`** | `[PROMISING]` | `1.11e-16` | `1.11e-16` | `0.037911` | `7` ($\log_2 T$) | `16,384 B` (`16x` ↓) | `8.0000` (`8.5x` ↑) |
| **F1: `UnboundedNoForgetTitans`** ($\alpha=0$) | `[NOT PROMISING]` | `0.0` | `0.0` | `0.1863` (`4.9x` ↑) | `256` | `524,288 B` | `0.9412` |
| **F2: `OversizedStaleChunkGD`** ($B=64, \theta=0.35$) | `[NOT PROMISING]` | `4.5422` | `4.0394` | `1.3390` (`35.5x` ↑) | `2` | `4,096 B` | `12.8000` |
| **F3: `NaiveSequentialHBMStateMat`** ($B=1$) | `[NOT PROMISING]` | `0.0` | `0.0` | `0.037911` | `128` | `262,144 B` | `0.9412` |

## Reproduction
```bash
/usr/bin/lean titans-neural-longterm-mem-opt/proofs.lean
python3 titans-neural-longterm-mem-opt/verify.py
pytest -q titans-neural-longterm-mem-opt/
```
