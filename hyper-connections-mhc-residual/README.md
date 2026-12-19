# `hyper-connections-mhc-residual/` — Multi-Stream mHC Doubly-Stochastic Sinkhorn Residual Kernels

## Problem Statement
Unconstrained multi-stream Hyper-Connections (HC) expand the residual highway to $n$ parallel streams but suffer exponential depth-$L$ signal explosion (`35,255.5x` composite spectral norm at $L=64$). Manifold-Constrained Hyper-Connections (mHC) project $H_l^{\text{res}}$ onto the Birkhoff polytope $\mathcal{B}_n$ of doubly-stochastic matrices. This lab implements log-domain Sinkhorn mHC projection and a single-pass register-fused forward/backward mHC kernel while falsifying three dead ends.

## Pathways & Headline Results ($L=64$ layers, $n=4$ streams, $d=32, B=16$)
| Pathway | Verdict | Depth-64 Spectral Norm | Max Marginal Err | Max Col Sum | Stream Mean Drift | HBM / Layer |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Algo 1: `LogDomainSinkhornMHCKernel`** | `[PROMISING]` | `1.000000000000` | `1.00e-12` | `1.0000` | `8.88e-16` | `8,192 B` (`3.0x` ↓) |
| **Algo 2: `FusedRegisterTileMHCKernel`** | `[PROMISING]` | `1.000000000000` | `1.00e-12` | `1.0000` | `8.88e-16` | `8,192 B` (`3.0x` ↓) |
| **F1: `UnconstrainedHyperConnections`** | `[NOT PROMISING]` | `35,255.52` | `inf` | `3.6330` | `30,548.17` | `24,576 B` |
| **F2: `RowStochasticOnlyRouting`** | `[NOT PROMISING]` | `1.2841` | `2.4951` | `3.4951` | `1.1686` | `24,576 B` |
| **F3: `UnfusedMultiPassMHC`** | `[NOT PROMISING]` | `1.000000000000` | `1.00e-12` | `1.0000` | `8.88e-16` | `24,576 B` (`3.0x` ↑) |

## Reproduction
```bash
/usr/bin/lean hyper-connections-mhc-residual/proofs.lean
python3 hyper-connections-mhc-residual/verify.py
pytest -q hyper-connections-mhc-residual/
```
