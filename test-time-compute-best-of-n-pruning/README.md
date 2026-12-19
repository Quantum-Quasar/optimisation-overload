# `test-time-compute-best-of-n-pruning`: `CalibPrune-TTC`

**Calibrated Early-Stopping Best-of-N & Beam Pruning (`CalibPrune-TTC`)** — difficulty-adaptive test-time compute allocation and verifier-calibrated PRM beam pruning across Easy / Medium / Hard reasoning prompts (`600` prompts, $L = 512$ tokens, prefix $p = 160$, budgets $N \in \{4, 8, 16, 32, 64, 128\}$).

## 1. Algorithm Overview

`CalibPrune-TTC` (`sim.py`) combines four mechanisms:
1. **Calibrated 2-Chain Probe & Early Stopping:** Runs 2 full probe chains; if they agree and mean Platt-calibrated verifier confidence $\ge 0.85$, stops immediately (saving $(N - 2) \cdot L$ tokens on Easy prompts).
2. **Difficulty-Adaptive Budget Reallocation:** Reallocates saved Easy-prompt tokens to launch $2.2\times N$ candidate prefixes on Hard prompts while keeping global average tokens strictly below $N \cdot L$ (`0.69x–0.96x`).
3. **Calibrated PRM Prefix Beam Pruning:** Prunes doomed trajectories at $p = 160$ tokens ($31.25\%$ of full length), retaining top `35%` (Medium) / `25%` (Hard) beams to full length $L = 512$.
4. **Thresholded Calibrated Verifier-Weighted Voting:** Aggregates `p^3` weights only over chains exceeding calibrated confidence `0.60` (preventing low-confidence systematic trap modes from outvoting certified solutions).

## 2. Verified Quantitative Results (`sim.py`, 600 Prompts)

| Budget $N$ | Method | Avg Tokens | Rel Compute | Overall Acc | Easy Acc | Med Acc | Hard Acc |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **8** | Uniform Best-of-N | 4,096 | 1.00x | 73.17% | 100.0% | 91.0% | 28.5% |
| **8** | Majority Voting | 4,096 | 1.00x | 55.50% | 100.0% | 61.0% | 5.5% |
| **8** | Naive Greedy Pruning | 1,632 | 0.40x | 66.17% | 100.0% | 81.0% | 17.5% |
| **8** | **`CalibPrune-TTC`** | **3,161** | **0.77x** | **78.00%** | **100.0%** | **95.0%** | **39.0%** |
| **32** | Uniform Best-of-N | 16,384 | 1.00x | 84.67% | 100.0% | 99.0% | 55.0% |
| **32** | Majority Voting | 16,384 | 1.00x | 62.50% | 100.0% | 87.0% | 0.5% |
| **32** | Naive Greedy Pruning | 6,528 | 0.40x | 83.17% | 100.0% | 99.5% | 50.0% |
| **32** | **`CalibPrune-TTC`** | **11,874** | **0.72x** | **91.33%** | **100.0%** | **100.0%** | **74.0%** |
| **64** | Uniform Best-of-N | 32,768 | 1.00x | 89.50% | 100.0% | 100.0% | 68.5% |
| **64** | **`CalibPrune-TTC`** | **23,041** | **0.70x** | **96.33%** | **100.0%** | **100.0%** | **89.0%** |
| **128** | Uniform Best-of-N | 65,536 | 1.00x | 95.00% | 100.0% | 99.5% | 85.5% |
| **128** | Majority Voting | 65,536 | 1.00x | 65.67% | 100.0% | 97.0% | 0.0% |
| **128** | Noisy Verifier BoN | 65,536 | 1.00x | 61.17% | 95.5% | 69.5% | 18.5% |
| **128** | **`CalibPrune-TTC`** | **45,322** | **0.69x** | **98.50%** | **100.0%** | **100.0%** | **95.5%** |

*Iso-accuracy highlight:* **`CalibPrune-TTC@64` (`96.33%`, `23,041` tok) beats `Uniform BoN@128` (`95.00%`, `65,536` tok) at `2.84x` fewer tokens.**

## 3. Lean 4 Theorem Inventory (`proofs.lean`)

9 pure Lean 4 core theorems (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `pass_at_n_monotone_decreasing_failure`
2. `pass_at_n_diminishing_marginal_returns`
3. `difficulty_adaptive_budget_conservation`
4. `adaptive_reallocation_strictly_improves`
5. `early_pruning_token_savings_bound`
6. `calibrated_early_stopping_savings`
7. `verifier_noise_crossover_threshold`
8. `majority_voting_systematic_trap_failure`
9. `pareto_dominance_transitivity`

## 4. Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/test-time-compute-best-of-n-pruning
python3 sim.py
python3 verify.py
python3 -m pytest -q
/home/spark/.elan/bin/lean proofs.lean
```
