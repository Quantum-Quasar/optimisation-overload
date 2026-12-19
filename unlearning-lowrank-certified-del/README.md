# Certified Machine Unlearning via Exact Low-Rank Hessian-Free Influence Removal

**Wave 34 Lab 3** — Achieves exact FP64 deletion for L2-regularized linear heads via rank-$m$ Woodbury downdating and verifiable strong-convexity $(\varepsilon,\delta)$-certified deletion for nonlinear models via Hessian-free Newton-CG.

## Headline Results (`n=800, d=64, m=16, rho=0.85` empirical; `n=10000, d=4096, m=16` cost model)

| Pathway | Param L2 / Max Err vs Retrain | Certified Bound | FLOP Reduction vs Retrain | Workspace (`d=4096`) |
| :--- | ---: | ---: | ---: | ---: |
| **Algo 1: `ExactWoodburyLowRankUnlearn`** | **2.47e-15** (exact FP64) | 0 (exact) | **710.33x** (86.33x vs F3) | 0.50 MB |
| **Algo 2: `HessianFreeCertifiedInfluence`** | **3.68e-6** | **4.05e-5** (valid, $\sigma=1.96\times 10^{-4}$) | **116.38x** | **0.125 MB** (1,024x vs F3) |
| **F1: `NaiveGradientAscentUnlearn`** | **8.539** (2.32Mx worse) | 204.53 (vacuous) | — | — |
| **F2: `FirstOrderDiagonalInfluence`** | **0.158** (87.1% rel err) | 13.43 | — | — |
| **F3: `FullHessianDirectInversion`** | Exact | Exact | 8.23x | **128.0 MB** ($O(d^2)$ wall) |

## Reproduction

```bash
/usr/bin/lean unlearning-lowrank-certified-del/proofs.lean
python3 unlearning-lowrank-certified-del/verify.py
pytest -q unlearning-lowrank-certified-del/
```
