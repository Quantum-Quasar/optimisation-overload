# `multi-token-prediction-mtp-heads/`

Native Multi-Token Prediction (MTP) auxiliary head self-speculation co-design evaluating optimal depth $D \in \{1..4\}$ against training FLOPs overhead, per-step verification cost, wasted speculative compute, and lifetime serving TCO.

## Problem Statement
Training native MTP auxiliary heads jointly with the LLM backbone enables draft-free self-speculation, but each extra head $k \in \{1..4\}$ adds `3.6%` training FLOPs overhead and `1.70 ms` per-step draft+verify latency while cumulative sequential survival $S_k = \prod_{j=1}^k p_j$ decays rapidly with depth.

## Novel Algorithms
1. **`MTP-CoDesign-Pareto-D2`**: Joint training-FLOPs + serving-speedup Pareto optimizer over $D \in \{0..4\}$, proving $D^* = 2$ is the global static TCO optimum (`1.70x` decode speedup, `+7.2%` training overhead, `29.07%` lifetime TCO reduction), strictly dominating $D=3$ (`28.24%` TCO) and $D=4$ (`23.86%` TCO, `1.58x` speedup).
2. **`Adaptive-Confidence-MTP-Gate`**: Dynamically gates active verification depth $d \in \{0, 1, 2\}$ per token against the exact marginal survival break-even threshold $(t_{\text{draft}} + t_{\text{ver}}) / t_{\text{base}}$, pushing net decode speedup to **`1.72x`**, cutting wasted speculative verification tokens from `52.5%` ($D=3$) / `40.9%` ($D=2$) down to **`34.6%`**, and achieving the highest lifetime TCO reduction (**`29.58%`**).

## Headline Results (`8,000` Mixed-Entropy Tokens: 40% Code, 35% Chat, 25% High-Entropy, Seed 42)
| Policy | Depth $D$ | Train FLOPs Ovh | $\mathbb{E}[\tau]$ | Mean Step | Net Speedup | Wasted Verify | Lifetime TCO Save |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Adaptive-Confidence-MTP-Gate` | **2 (gated)** | **7.2%** | 2.15 | **14.98 ms** | **1.72x** | **34.6%** | **29.58%** |
| `MTP-CoDesign-Pareto-D2` | **2** | **7.2%** | 2.18 | 15.40 ms | **1.70x** | 40.9% | **29.07%** |
| `MTP-Static-D1` | 1 | 3.6% | 1.73 | 13.70 ms | 1.52x | 26.8% | 24.66% |
| `Ungated-Static-D3-Mixed` | 3 | 10.8% | 2.43 | 17.10 ms | 1.70x | 52.5% | 28.24% |
| `DeepMTP-Static-D4` | 4 | 14.4% | 2.47 | 18.80 ms | 1.58x | 63.2% | 23.86% |
| `NoMTP-Standard-AR-D0` | 0 | 0.0% | 1.00 | 12.00 ms | 1.00x | 0.0% | 0.00% |

## Reproduction
```bash
/usr/bin/lean multi-token-prediction-mtp-heads/proofs.lean
python3 multi-token-prediction-mtp-heads/verify.py
pytest -q multi-token-prediction-mtp-heads/
```
