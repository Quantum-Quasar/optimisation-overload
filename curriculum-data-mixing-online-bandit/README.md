# Online Non-Stationary Multi-Domain Pretraining Data-Mixing Bandits

**Wave 31–32 Research Lab** (`curriculum-data-mixing-online-bandit/`)

## Problem Statement
Pretraining across $K=6$ heterogeneous domains (Web, Code, Math, Books, Science, Multilingual) exhibits strong non-stationarity: power-law marginal gains decay at different rates per domain, and mid-training curriculum shifts cause early-leader domains (Web) to saturate while harder domains (Math, Code) surge. Static mixes (Uniform, offline DoReMi) and stationary bandits incur massive dynamic regret.

## Methods Evaluated
- **Baselines:** `Oracle-Clairvoyant-Marginal` (exact upper bound), `Static-Uniform-Mix` ($1/K$), `Static-Initial-DoReMi` (fixed Phase-1 weights).
- **Novel Algorithm 1 (`Discounted-EXP3-MirrorDescent`):** Exponentially discounted ($\gamma=0.88$) entropic Online Mirror Descent with exploration floor $w_{\min}=0.03$.
- **Novel Algorithm 2 (`SlidingWindow-UCB-ScalingMix`):** Finite sliding-window ($W=24$) variance-aware UCB estimator with entropic simplex projection and exploration floor $w_{\min}=0.03$.
- **Falsified Dead Ends:** `Stationary-Undiscounted-EXP3` (D1: undiscounted cumulative scores + $1/\sqrt{t}$ decay) and `Greedy-Argmax-ZeroExplore` (D2: $w_{\min}=0$ pure greedy argmax).

## Headline Verified Results (300 steps, Shift at $t=100$, $K=6$)
| Pathway | Total Utility | Dynamic Regret | Phase-2 Regret | Worst-Domain Loss | Min Token Share |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Oracle-Clairvoyant-Marginal` | `226.06` | `0.00` | `0.00` | `2.79` | `3.00%` |
| `Static-Uniform-Mix` | `133.76` | `92.30` | `63.03` | `2.38` | `16.67%` |
| `Static-Initial-DoReMi` | `119.79` | `106.27` | `86.29` | `2.68` | `7.94%` |
| **`Discounted-EXP3-MirrorDescent`** | **`216.68`** | **`9.38`** | **`6.91`** | **`2.67`** | **`3.34%`** |
| **`SlidingWindow-UCB-ScalingMix`** | **`215.34`** | **`10.72`** | **`9.39`** | **`2.69`** | **`3.20%`** |
| `Stationary-Undiscounted-EXP3` (D1) | `160.55` | `65.51` | `50.28` | `2.36` | `8.01%` |
| `Greedy-Argmax-ZeroExplore` (D2) | `148.00` | `78.07` | `84.08` | `3.75` | `0.06%` (STARVED) |

## Reproduction
```bash
/usr/bin/lean curriculum-data-mixing-online-bandit/proofs.lean
python3 curriculum-data-mixing-online-bandit/verify.py
pytest -q curriculum-data-mixing-online-bandit/
```
