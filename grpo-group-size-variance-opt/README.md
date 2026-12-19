# GRPO Optimal Group-Size $G$ & Length-Normalized Advantage Variance Reduction

Under a fixed rollout FLOP budget $B_{\text{tot}} = M (c_{\text{prefill}} + G)$ per optimizer step, standard Group Relative Policy Optimization (GRPO) suffers from three interacting failure modes: tiny groups ($G = 2$) waste $\ge 50\%$ of rollouts on zero-variance degenerate groups, oversized groups ($G = 64$) collapse prompt diversity $M$, and per-group $1/\hat{\sigma}_m$ plus per-response $1/L_i$ normalization induces extreme-difficulty gradient spikes and verbosity bias.

## Pathways Tested

| Pathway | Verdict | Headline Result |
| :--- | :--- | :--- |
| **Algo 1: `FLOP-Optimal-G-Allocator`** | `[PROMISING]` | Finds $G^* = 8$ (`MSE = 0.1133`), cutting MSE by **4.03x** vs F1 ($G=2$) and **2.57x** vs F2 ($G=64$); two-stage adaptive probe boosts informative prompts by **1.25x** vs static $G=16$ |
| **Algo 2: `LenNorm-Unbiased-LOO-GRPO`** | `[PROMISING]` | Exact FP64 LOO parity (`2.22e-16`), eliminates **8.0x** length-penalty skew (spurious drift `1.397` $\to$ `3.47e-20`), and cuts 1-in-8 fluke spike by **1.32x** |
| **F1: Fixed Tiny Group ($G = 2$)** | `[NOT PROMISING]` | Only `30.8%` active groups (`>= 50%` degeneracy proved universally), **4.03x** higher MSE (`0.4566`) |
| **F2: Oversized Group ($G = 64$)** | `[NOT PROMISING]` | Collapses $M_{\text{eff}}$ from `18.91` to `3.88`, **2.57x** higher MSE (`0.2908`) |
| **F3: Standard GRPO ($1/\hat{\sigma}_m$ + $1/L_i$)** | `[NOT PROMISING]` | **8.0x** per-token length bias ($L=64$ vs $512$), spurious drift `1.397`, fluke spike `2.646` |

## Reproduction

```bash
/usr/bin/lean grpo-group-size-variance-opt/proofs.lean
python3 grpo-group-size-variance-opt/verify.py
pytest -q grpo-group-size-variance-opt/
```
