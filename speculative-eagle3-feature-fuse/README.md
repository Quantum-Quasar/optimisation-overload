# EAGLE-3 Multi-Layer Hidden-Feature Fusion Draft Head (`speculative-eagle3-feature-fuse`)

**Wave 76 — Inference Serving, Caching & Scheduling**

## Problem Statement
Single-layer draft heads (EAGLE-1) conditioned only on the top target hidden state $h_L$ miss early syntactic and mid-layer semantic signals, capping acceptance length $\tau$. Conversely, concatenating all $L = 80$ layers explodes `[80d -> d]` projection latency, and fixed deep drafting (`K = 12`) wastes tail steps on high-entropy spans.

## Pathways Tested
1. **`EAGLE3-TriLayer-Fuse-Head` (Novel 1):** Fuses 3 spaced layers `{2, 40, 78}` (`[3d -> d]`) into a lightweight 1-layer draft head (`K = 6`).
2. **`Entropy-Adaptive-EAGLE3-Depth` (Novel 2):** Combines TriLayer fusion with online entropy-adaptive draft-depth stopping (`K <= 8`).
3. **D1 `TopLayer-Only-EAGLE1`:** Top-layer-only conditioning (`F = 1`, `K = 6`).
4. **D2 `AllLayer-Concat-DraftHead`:** All 80 layers concatenated (`F = 80`, `K = 6`).
5. **D3 `Fixed-Deep-Draft-K12`:** TriLayer fusion with unadaptive deep drafting (`K = 12`).

## Headline Quantitative Results (`H100-SXM5-70B-80L`, Mixed-Entropy Workload)
| Method | Fused Layers | Mean Draft `K` | Mean Accepted `tau` | Draft Step | Net Speedup | High-Entropy Speedup | Max TVD (FP64) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Entropy-Adaptive-EAGLE3-Depth`** | **3** | **5.50** | **3.66** | **0.72 ms** | **2.70x** | **1.45x** | `2.5e-17` |
| **`EAGLE3-TriLayer-Fuse-Head`** | **3** | **6.00** | **3.46** | **0.72 ms** | **2.49x** | **1.28x** | `2.5e-17` |
| D1 `TopLayer-Only-EAGLE1` | 1 | 6.00 | 2.41 | 0.61 ms | 1.80x | 1.13x | `2.5e-17` |
| D2 `AllLayer-Concat-DraftHead` | 80 | 6.00 | 3.59 | 4.95 ms | 1.14x | 0.58x | `2.5e-17` |
| D3 `Fixed-Deep-Draft-K12` | 3 | 12.00 | 4.20 | 0.72 ms | 2.37x | 1.01x | `2.5e-17` |

## Reproduction
```bash
/usr/bin/lean speculative-eagle3-feature-fuse/proofs.lean
python3 speculative-eagle3-feature-fuse/verify.py
pytest -q speculative-eagle3-feature-fuse/
```
