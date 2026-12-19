# `reward-model-ensemble-disagree-al`

Active-learning preference query selection via reward-model ensemble epistemic disagreement (BALD) + orthogonal batch diversity, cutting human/AI preference labeling compute by **5.77x**.

## Pathways Tested
- **Algo 1 (`BALD-Epistemic-AL`)**: Exact $K=5$ randomized-prior ensemble BALD mutual information $H(\bar{p}) - \frac{1}{K}\sum_k H(p_k)$.
- **Algo 2 (`Diverse-BALD-DPP-AL`)**: BALD epistemic disagreement paired with greedy cosine-dissimilarity batch diversification.
- **F1 (`Uniform-Random-Labeling`)**: Standard passive uniform random sampling.
- **F2 (`Aleatoric-Entropy-Trap`)**: Total predictive entropy $H(\bar{p})$ without subtracting aleatoric noise.
- **F3 (`Greedy-Var-NoDiv-ClusterTrap`)**: Pure top-$B$ ensemble variance without batch diversity.

## Headline Results ($N=1800$ pool, $d=16$, $K=5$ ensemble, batch $B=12$)
| Pathway | Labels to 90% Acc | Reduction vs F1 | Acc @ 120 Labels | Aleatoric Waste (@120) | Batch Redundancy (@120) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Algo 1: `BALD-Epistemic-AL`** | 112 | **4.54x** | 91.10% | **0.0%** | 0.636 | `[PROMISING]` |
| **Algo 2: `Diverse-BALD-DPP-AL`** | **88** | **5.77x** | **95.60%** | **0.0%** | **0.434** | `[PROMISING]` |
| F1: `Uniform-Random-Labeling` | 508 | 1.00x | 70.50% | 13.9% | 0.803 | `[NOT PROMISING]` |
| F2: `Aleatoric-Entropy-Trap` | 376 | 1.35x | 66.70% | **87.0%** | 0.519 | `[NOT PROMISING]` |
| F3: `Greedy-Var-NoDiv-ClusterTrap` | 100 | 5.08x | 93.80% | 0.0% | 0.627 | `[NOT PROMISING]` |

## Reproduction
```bash
/usr/bin/lean reward-model-ensemble-disagree-al/proofs.lean
python3 reward-model-ensemble-disagree-al/verify.py
pytest -q reward-model-ensemble-disagree-al/
```
