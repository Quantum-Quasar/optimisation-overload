# `omni-modal-early-fusion-routing/`

Modality-aware MoE expert routing and information-density token-budget allocation for unified early-fusion Text-Image-Audio-Video Omni models without modality collapse.

## Problem Statement
In unified early-fusion Omni-MoE transformers (87.5% visual tokens, 12.5% high-density Text+Audio tokens across $E=16$ experts), standard Top-$k$ routers suffer **modality collapse**: high-volume visual tokens flood shared experts, starving Text/Audio tokens (`58.5%` minority drop rate), while uniform token pruning destroys sparse semantic tokens and static modality silos eliminate cross-modal alignment (`0.00` fusion) and waste idle experts (`0.9215` load CV).

## Tested Pathways
- **Novel Algorithm 1 (`ModSinkhorn-MoE`)**: Per-modality Sinkhorn-Knopp equilibrium routing with modality-stratified capacity floors. Guarantees `0.0000` minority drop, `0.0033` load CV, and `1.00` cross-modal expert co-activation.
- **Novel Algorithm 2 (`InfoBudget-Omni`)**: Information-density adaptive token-budget allocator paired with `ModSinkhorn-MoE`. Bypasses low-novelty static visual patches (`novelty < 0.20`) via a `0.05x` residual gate while preserving full Top-2 compute for Text/Audio and dynamic visual tokens.
- **F1 (`Global-TopK-Unconstrained`)**: Standard global Top-2 MoE with fixed capacity factor `1.0`.
- **F2 (`Hard-Modality-Siloed-MoE`)**: Static disjoint 4-expert silos per modality.
- **F3 (`Uniform-Random-Token-Pruning`)**: Uniform 50% random token dropping.

## Headline Quantitative Results (8 Batches, $N=1024$, $E=16$, `seed=2026`)
| Pathway | Minority Drop | Load CV | Cross-Modal Fusion | MoE FLOPs Ratio | Semantic Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ModSinkhorn-MoE` (Algo 1)** | **0.0000** | **0.0033** | **1.00** | 0.999x | **0.2281** |
| **`InfoBudget-Omni` (Algo 2)** | **0.0000** | **0.0208** | **1.00** | **0.456x (2.19x savings)** | **0.2199** |
| `Global-TopK` (F1) | 0.5850 | 0.1486 | 1.00 | 0.916x | 1.0055 |
| `Hard-Siloed` (F2) | 0.0000 | 0.9215 | 0.00 | 1.000x | 0.7049 |
| `Uniform-Prune` (F3) | 0.5020 | 0.1812 | 1.00 | 0.498x | 0.7652 |

## Reproduction
```bash
/usr/bin/lean omni-modal-early-fusion-routing/proofs.lean
python3 omni-modal-early-fusion-routing/verify.py
pytest -q omni-modal-early-fusion-routing/tests/
```
