# Mixed-Precision Bit Allocation via Exact Hutchinson Trace Hessian Knapsack DP (`mixed-precision-hessian-bitalloc`)

## Problem Statement
Quantizing all transformer layers and channels uniformly to 4 bits ignores $100\times$ Hessian trace skew across layers (attention vs FFN, first/last layers) and intra-layer outlier channels, while greedy sensitivity-ratio heuristics fail on discrete $\{2, 3, 4, 6, 8\}$-bit knapsack boundaries.

## Algorithms Tested
- **Novel Algorithm 1 (`Exact-Hutchinson-Knapsack-DP`):** Variance-reduced Rademacher / Hutch++ Hessian trace estimation + exact Multiple-Choice Knapsack DP over $\{2, 3, 4, 6, 8\}$-bit choices (`0.00e+00` gap vs brute force).
- **Novel Algorithm 2 (`ChannelGroup-Pareto-MCKP`):** Two-level layer + 4-channel-group exact MCKP DP capturing intra-layer outlier channel Hessian skew at identical average bit budgets.
- **Dead End D1 (`Uniform-4Bit-Allocation`):** Homogeneous 4-bit allocation across all layers and channels.
- **Dead End D2 (`Greedy-Ratio-BitAlloc`):** Greedy marginal gain-per-bit upgrade heuristic without DP (plus Gaussian vs Rademacher Hutchinson trace comparison).

## Headline Results (12-Layer Heterogeneous Transformer, `4.00` avg bits/param)
| Method | Second-Order Perturbation | Avg Bits | Improvement vs Uniform-4b |
| :--- | :---: | :---: | :---: |
| `Exact-Hutchinson-Knapsack-DP` (Layer) | **0.303345** | 4.000 | **2.75x** |
| `ChannelGroup-Pareto-MCKP` (Channel) | **0.155484** | 4.000 | **5.36x** (**1.95x** vs Layer-DP) |
| `Uniform-4Bit-Allocation` (D1) | 0.833984 | 4.000 | 1.00x |
| `Greedy-Ratio-BitAlloc` (D2) | Suboptimal on knapsack boundaries (`170.0` vs `164.0` exact DP counterexample) | — | — |

- **Trace Estimation:** Rademacher achieves `0.00e+00` diagonal error vs Gaussian `51.7`; Hutch++ cuts spiked Hessian trace error by **`624.7x`** (`0.21` vs `132.39`).
- **Exactness:** `0.00e+00` optimality gap vs exhaustive brute force on 6-layer (`15,625` states) benchmark.

## Reproduction
```bash
/usr/bin/lean mixed-precision-hessian-bitalloc/proofs.lean
python3 mixed-precision-hessian-bitalloc/verify.py
pytest -q mixed-precision-hessian-bitalloc/
```
