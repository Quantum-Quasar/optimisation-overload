# Exact DP Activation Checkpointing Pareto Frontier for Heterogeneous Transformer/SSM Blocks

**Wave 31–32 Research Lab** (`activation-checkpoint-pareto-dp/`)

## Problem Statement
Hybrid architectures (Jamba, Nemotron-H, Zamba) interleave heterogeneous Attention, SSM/Mamba-2, SwiGLU MLP, and MoE FFN operators whose activation memory and recompute FLOP/byte ratios vary by $>4.6\times$ (`0.375` to `1.75 GFLOP/MB`). Uniform stride-$\sqrt{L}$ checkpointing and naive largest-activation-first eviction waste substantial recompute FLOPs at any given HBM budget.

## Methods Evaluated
- **Baselines:** `Store-All-NoCheckpoint` (`15,360 MB`, OOMs `5,600 MB` budget), `Checkpoint-All-Blocks` (`0 MB`, `12,000 GFLOPs`).
- **Novel Algorithm 1 (`Exact-Block-Pareto-DP`):** Exact dynamic programming with lossless Pareto-dominance pruning computing the complete 99-point block-level `(HBM, Recompute)` frontier.
- **Novel Algorithm 2 (`SubOp-Selective-Pareto-DP`):** Operator-level Pareto DP over 64 sub-operators (Attention core, SSM scan, SwiGLU MLP, MoE FFN), computing the complete 121-point operator frontier.
- **Falsified Dead Ends:** `Uniform-Stride-Hetero-Checkpoint` (D1: best homogeneous stride-$k$) and `Greedy-Largest-Activation-Only` (D2: descending activation bytes ignoring FLOP/byte ratio).

## Headline Verified Results (32-Layer Hybrid Stack, HBM Budget = `5,600 MB`)
| Pathway | Peak Act HBM | Recompute FLOPs | Fits 5.6 GB? | vs `SubOp-Selective-Pareto-DP` |
| :--- | :---: | :---: | :---: | :---: |
| `Store-All-NoCheckpoint` | `15,360 MB` | `0 GFLOPs` | **No (OOM)** | — |
| `Checkpoint-All-Blocks` | `0 MB` | `12,000 GFLOPs` | Yes | `+169.06%` excess |
| **`Exact-Block-Pareto-DP`** | **`5,600 MB`** | **`6,720 GFLOPs`** | **Yes** | `+50.67%` vs sub-op (`-8.7%` vs uniform) |
| **`SubOp-Selective-Pareto-DP`** | **`5,600 MB`** | **`4,460 GFLOPs`** | **Yes** | **Optimal (`-39.4%` vs uniform, `-42.8%` vs greedy)** |
| `Uniform-Stride-Hetero-Checkpoint` (D1, $k=4$) | `4,480 MB` | `7,360 GFLOPs` | Yes | **`+65.02%` excess** |
| `Greedy-Largest-Activation-Only` (D2) | `5,600 MB` | `7,800 GFLOPs` | Yes | **`+74.89%` excess** |

## Reproduction
```bash
/usr/bin/lean activation-checkpoint-pareto-dp/proofs.lean
python3 activation-checkpoint-pareto-dp/verify.py
pytest -q activation-checkpoint-pareto-dp/
```
