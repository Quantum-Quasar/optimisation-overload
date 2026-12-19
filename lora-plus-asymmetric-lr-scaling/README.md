# `lora-plus-asymmetric-lr-scaling`

Exact infinite-width ($\mu$P) asymmetric learning-rate ratio ($\lambda = \eta_B / \eta_A$) optimization for LoRA and DoRA convergence speed with **zero extra optimizer memory**.

## Problem Statement
Standard LoRA uses symmetric learning rates ($\eta_A = \eta_B$), which breaks $\mu$P feature-learning scaling as model width $n$ grows: either $B$ updates vanish at $\Theta(1/n)$ or $A$ updates explode at $\Theta(n)$.

## Pathways Tested
- **Algo 1 (`MuP-Asym-LoRA+`)**: Width-scaled $\mu$P ratio $\lambda(n) = 2(n / n_{\text{ref}})$ with $\eta_B = \Theta(1)$ and $\eta_A = \Theta(1/n)$.
- **Algo 2 (`Spectral-DoRA-MuP`)**: Exact $O(nrB)$ DoRA directional-magnitude decomposition paired with $\mu$P asymmetric ratio and early-phase $B$ alignment boost.
- **F1 (`Symmetric-LoRA-EqualLR`)**: Standard equal-LR LoRA ($\lambda = 1$).
- **F2 (`Inverted-Ratio-LoRA`)**: Inverted ratio ($\lambda = 1/16$, $\eta_A \gg \eta_B$).
- **F3 (`Unbounded-Ratio-Divergence`)**: Uncapped ratio ($\lambda = 256 \cdot n / n_{\text{ref}}$) breaching curvature stability.

## Headline Results ($n = 512$, rank $r = 8$, 80 AdamW steps)
| Pathway | Steps to Target ($L \le 0.25$) | Final Loss | Speedup vs F1 | Extra Memory | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Algo 1: `MuP-Asym-LoRA+`** | **32** | **0.0014** | **2.53x** | 0 B | `[PROMISING]` |
| **Algo 2: `Spectral-DoRA-MuP`** | **41** | **0.0113** | **1.98x** | 0 B | `[PROMISING]` |
| F1: `Symmetric-LoRA-EqualLR` | >80 (fail) | 0.2544 | 1.00x | 0 B | `[NOT PROMISING]` |
| F2: `Inverted-Ratio-LoRA` | >80 (fail) | 2.9563 | <0.4x | 0 B | `[NOT PROMISING]` |
| F3: `Unbounded-Ratio-Divergence` | Diverged | 261.41 | N/A | 0 B | `[NOT PROMISING]` |

## Reproduction
```bash
/usr/bin/lean lora-plus-asymmetric-lr-scaling/proofs.lean
python3 lora-plus-asymmetric-lr-scaling/verify.py
pytest -q lora-plus-asymmetric-lr-scaling/
```
