# `synthetic-curriculum-difficulty-irt/`

**Wave 47 Research Lab** — Item Response Theory (IRT) adaptive difficulty calibration for synthetic math/code data generation maximizing sample efficiency per FLOP.

## Problem Statement
Generating synthetic math and code problems at fixed or heuristic difficulty wastes synthesis and RLVR rollout FLOPs on problems that are either already solved ($p \to 1$) or impossibly hard ($p \to 0$). Under 2PL IRT, both extremes collapse Fisher information $I(\theta; a, b) = a^2 p(1-p)$ and starve policy-gradient signal.

## Algorithms & Baselines
- **Novel Algorithm 1 (`IRT-2PL-ZoneOfProximal-Generator`)**: Online Bayesian EAP ability tracker $\hat{\theta}_t$ steering synthetic difficulty to the peak-Fisher frontier $b^* = \hat{\theta}_t$.
- **Novel Algorithm 2 (`FLOP-Aware-MultiScale-IRT-Router`)**: Maximizes Fisher information per FLOP $\arg\max_b \frac{I(\hat{\theta}_t; a, b)}{C_{\text{gen}}(b) + C_{\text{ver}}(b)}$, shifting $b_{\text{opt}}$ slightly below $\theta_t$ when frontier teacher generation costs grow quadratically.
- **Falsified Baselines**: F1 (static uniform $b \sim \text{Uniform}[-4, 4]$), F2 (hardest-only $b = \theta + 3.0$), F3 (uncalibrated length/keyword proxy with $\sigma_{\text{err}} = 2.2$).

## Headline Results
| Strategy | Info / FLOP | Informative Items | Ability Gain ($\Delta \theta$) | Gain vs F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Algo 1 (`IRT-2PL-ZPD`)** | `0.4255` | `100.0%` | `+1.067` | **6.65x** |
| **Algo 2 (`FLOP-Aware Router`)** | `0.4261` | `100.0%` | `+1.063` | **6.66x** (`1.23x` vs Algo 1 at $\theta=2$) |
| F1 (`Uniform`) | `0.0640` | `30.31%` | `+0.375` | `1.00x` |
| F2 (`Hardest-Only`) | `0.0151` | `0.00%` | `+0.068` | `0.24x` (`28.16x` worse) |
| F3 (`Length Proxy`) | `0.1560` | `37.97%` | `+0.483` | `2.44x` (`2.73x` worse) |

## Reproduction
```bash
/usr/bin/lean synthetic-curriculum-difficulty-irt/proofs.lean
python3 synthetic-curriculum-difficulty-irt/verify.py
pytest -q synthetic-curriculum-difficulty-irt/
```
