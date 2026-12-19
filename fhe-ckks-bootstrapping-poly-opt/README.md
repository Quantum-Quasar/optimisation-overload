# CKKS FHE Minimax Polynomial Approximation & Bootstrapping Minimization

## Problem Statement
Encrypted Transformer inference under Cheon-Kim-Kim-Song (CKKS) Fully Homomorphic Encryption (FHE) is bottlenecked by two coupled walls:
1. **Non-polynomial activations (ReLU, GELU, Softmax)** require high-degree polynomial approximations whose multiplicative depth exhausts CKKS ciphertext levels.
2. **CKKS Bootstrapping** refreshes exhausted levels at high cost (~180x a ciphertext-ciphertext multiplication), so naive evaluation (Horner's method) or naive per-layer bootstrapping dominates end-to-end latency.

## Pathways Tested
- **Novel Algorithm 1 (`CompositeMinimaxBSGSEvaluator`)**: Combines 3-stage odd degree-3 composite minimax sign for ReLU (eff. degree 28, depth 7), degree-11 Chebyshev minimax + Paterson-Stockmeyer BSGS for GELU (depth 4), and range-reduced $2^4$-squaring $\exp$ + 7-step Goldschmidt reciprocal for Softmax (depth 14).
- **Novel Algorithm 2 (`DPBootstrapLevelScheduler`)**: Exact dynamic programming level-packing scheduler that minimizes total CKKS bootstraps and total FHE cost across a 12-layer encrypted Transformer (`L_max=28`, `L_boot=14`, `L_avail=14`).
- **F1 (`MonomialTaylorHornerEval`)**: Maclaurin/Taylor expansion of GELU evaluated via Horner's method.
- **F2 (`GreedyPerLayerBootstrap`)**: Inserting a CKKS bootstrap after every nonlinear layer.
- **F3 (`UnscaledSoftmaxHighDegreePoly`)**: Direct degree-7/15 monomial $\exp$ on $[-8, 0]$ without range reduction.

## Headline Quantitative Results (12-Layer Transformer, `L_avail=14`, `seed=42`)
| Pathway | Metric | Depth / Bootstraps | Verdict |
| :--- | :--- | :--- | :--- |
| **Algo 1: `CompositeMinimaxBSGSEvaluator`** | ReLU `L_inf=0.01682`; GELU `L_inf=0.00350` (`relL2=0.00128`); Softmax `L_inf=0.00011` (`relL2=0.00020`) | ReLU d=7 (eff 28), GELU d=4, Softmax d=14 | `[PROMISING]` |
| **Algo 2: `DPBootstrapLevelScheduler`** | `5` bootstraps, total FHE cost `996.0` (`2.40x` fewer boots & `2.27x` lower cost vs F2; `2.14x` vs F1) | 5 bootstraps / 12 layers | `[PROMISING]` |
| **F1: `MonomialTaylorHornerEval`** | GELU `L_inf=71.44` on `[-4, 4]`; FHE cost `2136.0` (`2.14x` slower) | Depth 11 / 11 bootstraps | `[NOT PROMISING]` |
| **F2: `GreedyPerLayerBootstrap`** | `12` bootstraps, total FHE cost `2256.0` (`2.27x` cost overhead) | 12 bootstraps / 12 layers | `[NOT PROMISING]` |
| **F3: `UnscaledSoftmaxHighDegreePoly`** | Softmax `L_inf=0.6890`, `relL2=1.4269` (142.7% error) | Depth 12 | `[NOT PROMISING]` |

## Reproduction Commands
```bash
/usr/bin/lean fhe-ckks-bootstrapping-poly-opt/proofs.lean
python3 fhe-ckks-bootstrapping-poly-opt/verify.py
pytest -q fhe-ckks-bootstrapping-poly-opt/
```
