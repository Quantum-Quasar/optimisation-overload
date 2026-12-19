# `rwkv7-goose-state-evolution-opt/` — Hardware-Fused RWKV-7 Generalized Delta-Rule Kernels

## Problem Statement
RWKV-7 ("Goose") replaces diagonal-only state decay with a generalized delta-rule transition $S_t = S_{t-1}(\operatorname{diag}(w_t) - \hat{\kappa}_t (a_t \odot \hat{\kappa}_t)^\top) + v_t k_t^\top$, enabling in-place associative memory overwrite with $O(1)$ decode memory. Naive unfused kernels spill $S_t$ to HBM 4 times per token (`0.5373` FLOPs/B AI). This lab builds a division-free chunk-wise WY parallel scan and a single-pass fused SRAM $O(1)$ decode kernel while falsifying three dead ends.

## Pathways & Headline Results ($T=128, d=16, C=16$)
| Pathway | Verdict | Max State Err | Max Output Err | Overwrite MSE | HBM Traffic | AI (FLOPs/B) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Algo 1: `ChunkedWYGeneralizedDeltaScan`** | `[PROMISING]` | `2.22e-16` | `3.89e-16` | `3.17e-6` | `32,768 B` (`16.75x` ↓) | `9.0000` (`16.75x` ↑) |
| **Algo 2: `FusedSRAMRegisterO1Decode`** | `[PROMISING]` | `1.67e-16` | `2.22e-16` | `3.17e-6` | `155,648 B` (`3.53x` ↓) | `1.8947` (`3.53x` ↑) |
| **F1: `DiagonalDecayOnlyAblation`** | `[NOT PROMISING]` | `0.7996` | `1.9491` | `0.099891` (`31,509x` ↑) | `155,648 B` | `1.8947` |
| **F2: `UnnormalizedKappaExplosion`** | `[NOT PROMISING]` | `1984.35` | `3534.03` | `inf` (`norm=9630.9`) | `155,648 B` | `1.8947` |
| **F3: `UnfusedGlobalHBMStateSpill`** | `[NOT PROMISING]` | `0.0` | `0.0` | `3.17e-6` | `548,864 B` | `0.5373` |

## Reproduction
```bash
/usr/bin/lean rwkv7-goose-state-evolution-opt/proofs.lean
python3 rwkv7-goose-state-evolution-opt/verify.py
pytest -q rwkv7-goose-state-evolution-opt/
```
