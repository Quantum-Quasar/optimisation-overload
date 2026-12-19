# Loss-Free Bias-Updated & Sinkhorn-Knopp Optimal-Transport MoE Routing

## Problem Statement
Mixture-of-Experts (MoE) routers under Zipfian/skewed token-to-expert distributions face a three-way trade-off between **dropped tokens**, **straggler load imbalance**, and **auxiliary-loss gradient interference**. Hard capacity caps drop tokens on hot experts; heavy auxiliary losses distort gating weights; and unstabilized linear-domain Sinkhorn-Knopp overflows to `NaN`/`Inf` at sharp temperatures.

## Pathways Tested
- **Algo 1 (`LossFreeBiasPIDRouter`)**: Auxiliary-loss-free PI bias updates with zero-sum projection (`b <- b - mean(b)`), decoupling routing selection (`logits + b`) from unperturbed gating weights (`sigmoid(logits)`).
- **Algo 2 (`SinkhornOTTopKRouter`)**: Log-domain stabilized Sinkhorn-Knopp optimal transport with dual gauge fixing (`mean(v) = 0`) and capacity-respecting top-$k$ assignment.
- **F1 (`NaiveTopKHardCapacity`)**: Standard GShard/Switch hard-capacity top-$k$ routing at $C_f = 1.0$.
- **F2 (`HeavyAuxLossRouter`)**: High-$\alpha$ auxiliary load-balancing loss ($\alpha = 0.5$) directly updating router logits.
- **F3 (`UnstabilizedLinearSinkhorn`)**: Linear-domain Sinkhorn-Knopp without log-sum-exp stabilization at $\tau = 0.02$.

## Headline Quantitative Results ($N=1024, E=16, k=2$, Zipfian skew $= 3.0$)
| Pathway | Drop Rate | Max/Mean Load | Affinity | Aux Grad Interference | Marginal Err | Valid? |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Algo 1: `LossFreeBiasPIDRouter`** | `0.00%` | `1.1172x` | `0.7976` | `0.0000` | `0.1172` | Yes |
| **Algo 2: `SinkhornOTTopKRouter`** | `0.00%` | `1.0000x` | `0.7991` | `0.0000` | `1.55e-11` | Yes |
| **F1: `NaiveTopKHardCapacity`** | `41.31%` (846/2048) | `1.0000x` (capped) | — | `0.0000` | — | Drops |
| **F2: `HeavyAuxLossRouter`** | `0.00%` | balanced | `0.7406` | `1.5311` | — | Distorted |
| **F3: `UnstabilizedLinearSinkhorn`** | `100.0%` | `Inf` | `0.0000` | `0.0000` | `Inf` | **No (`NaN`)** |

## Reproduction
```bash
/usr/bin/lean moe-router-load-balance-sinkhorn/proofs.lean
python3 moe-router-load-balance-sinkhorn/verify.py
pytest -q moe-router-load-balance-sinkhorn/
```
