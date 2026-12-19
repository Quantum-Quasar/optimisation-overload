# Sparse Upcycling from Dense Checkpoints: Router Warm-Start & Expert Symmetry Breaking

## Problem Statement
Upcycling a pretrained dense MLP into an $E$-expert MoE layer faces a sharp trade-off at step 0: naive cloning with a zero-initialized router preserves the dense function but traps all experts in permanent symmetry (cosine similarity $= 1.000$), whereas adding large Gaussian noise breaks symmetry at the cost of destroying pretrained representations, and unnormalized top-$k$ weights shrink step-0 output by $\approx k / E$.

## Algorithms & Baselines
- **Novel Algorithm 1 (`ZeroSum-Orthogonal-WarmStart-Upcycle`):** Paired anti-symmetric perturbations $(W + \Delta, W - \Delta)$ + cluster-centroid router warm-start + renormalized top-$k$ gating.
- **Novel Algorithm 2 (`ExactPreserve-CentroidWarmStart-Upcycle`):** Exact dense cloning + renormalized top-$k$ gating (`< 1e-13` step-0 parity) + cluster-centroid router warm-start that immediately routes distinct domains to distinct experts so gradients diverge in 1 step (`>= 8%` loss reduction over continued dense training).
- **Dead End D1 (`Naive-Clone-ZeroRouter-SymmetryTrap`):** Falsified by permanent symmetry lock (`cosine >= 0.99`).
- **Dead End D2 (`LargeGaussian-Perturb-Upcycle`):** Falsified by `>= 90%` step-0 output destruction.
- **Dead End D3 (`Unnormalized-TopK-Scaling-Upcycle`):** Falsified by `>= 50%` step-0 output shrinkage.

## Reproduction
```bash
/usr/bin/lean moe-upcycling-dense-to-sparse/proofs.lean
python3 moe-upcycling-dense-to-sparse/verify.py
pytest -q moe-upcycling-dense-to-sparse/
```
