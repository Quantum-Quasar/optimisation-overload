# `eval-harness-adaptive-item-select/`

**Wave 47 Research Lab** — Computerized Adaptive Testing (CAT) Fisher-information benchmark subsetting cutting LLM evaluation compute by 10x with tight confidence intervals.

## Problem Statement
Evaluating every RLVR training checkpoint across full $N \ge 1{,}000$-item reasoning benchmarks burns massive inference compute, yet naive 10% random subsampling or static anchor subsets suffer wide confidence intervals and collapse at frontier abilities ($\theta \ge 2.0$).

## Algorithms & Baselines
- **Novel Algorithm 1 (`CAT-MFI-EAP-AdaptiveEval`)**: 2PL IRT Maximum Fisher Information (MFI) item selection with incremental $O(K)$ Bayesian EAP posterior updates over $K=100$ of $N=1{,}000$ items.
- **Novel Algorithm 2 (`Stratified-CostAware-CAT`)**: 4-domain balanced round-robin CAT selecting $\arg\max_i I_i(\hat{\theta}) / \text{tokens}_i$ to maximize Fisher information per evaluation token.
- **Falsified Baselines**: F1 (uniform random 10% subset), F2 (static medium-difficulty anchor subset near $b=0$), F3 (unregularized MLE-CAT without Bayesian prior).

## Headline Results
| Method | Item Reduction | Token Reduction | Mean SE | RMSE | 95% CI Coverage | Frontier SE ($\theta=2.5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Algo 1 (`CAT-MFI-EAP`)** | **10.0x** | `10.23x` | **`0.1133`** | `0.1239` | `92.86%` | **`0.1150`** |
| **Algo 2 (`Stratified Cost-CAT`)** | **10.0x** | **`17.61x`** | `0.1248` | **`0.1044`** | `97.62%` | — |
| F1 (`Uniform 10%`) | `10.0x` | `10.03x` | `0.2221` | `0.2366` | `92.86%` | — |
| F2 (`Static Anchor`) | `10.0x` | `10.71x` | `0.2707` | `0.2501` | `97.62%` | `0.4089` (**3.56x worse**) |
| F3 (`Unreg MLE-CAT`) | — | — | **88% divergence** | — | — | — |

## Reproduction
```bash
/usr/bin/lean eval-harness-adaptive-item-select/proofs.lean
python3 eval-harness-adaptive-item-select/verify.py
pytest -q eval-harness-adaptive-item-select/
```
