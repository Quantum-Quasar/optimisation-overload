# Mathematical Proofs: `reward-model-ensemble-disagree-al`

All core uncertainty-decomposition, labeling-compute savings, and batch-diversity inequalities are machine-checked in Lean 4.36.0 (`proofs.lean`, pure `Init`, 0 `sorry`, 0 custom axioms).

## 1. Epistemic vs. Aleatoric Decomposition (BALD)
For an ensemble of $K \ge 2$ randomized-prior Bradley-Terry reward models $\{r_k\}_{k=1}^K$ predicting preference probabilities $p_k(x) = \sigma(r_k(y_1) - r_k(y_2))$ with mean $\bar{p}(x) = \frac{1}{K}\sum_{k=1}^K p_k(x)$:
$$I(y; \theta \mid x) = \underbrace{H(\bar{p}(x))}_{\text{Total Uncertainty}} - \underbrace{\frac{1}{K}\sum_{k=1}^K H(p_k(x))}_{\text{Aleatoric Noise}}.$$
- On pure aleatoric tie pairs where all models agree $p_k \approx 0.5$, total entropy $H(\bar{p}) = \ln 2$ is maximal, but $H_{\text{cond}} = \ln 2$ as well, yielding $I(y; \theta \mid x) = 0$ (`aleatoric_trap_zero_epistemic`).
- Conversely, whenever ensemble members disagree on a boundary pair ($p_k$ split near $0$ and $1$), $H(\bar{p})$ is large while $H_{\text{cond}}$ is small, maximizing epistemic gain (`higher_epistemic_lower_aleatoric`).

## 2. 5x Labeling Compute Reduction & Batch Diversity
- If active epistemic selection reaches target preference accuracy in $n_{\text{AL}}$ labels while uniform random labeling requires $n_{\text{rand}} \ge 5 n_{\text{AL}}$, total annotation compute and spend drop by at least $4 n_{\text{AL}}$ labels (`five_x_label_compute_savings`, `label_cost_five_x_reduction`).
- In batch mode ($B = 12$), greedy top-$B$ selection without diversity collapses onto near-duplicate clusters (`diverse_batch_strictly_more_directions`), which `Diverse-BALD-DPP-AL` eliminates via multiplicative cosine-dissimilarity gating $(1 - 0.95 |\cos(\Delta\phi_i, \Delta\phi_j)|)$.
