# `wsd-warmup-stable-decay-lr-sched`: `WSD-BranchOpt`

**Warmup-Stable-Decay (WSD) LR Schedule & Checkpoint Branching (`WSD-BranchOpt`)** — optimizing the cooldown shape (`1 - sqrt` vs `cosine` vs `linear`) and decay fraction $\rho_{\text{decay}}$ (`1%..50%`) under multi-mode river-valley SGD loss dynamics, and quantifying continual-pretraining compute savings across `1T -> 2T -> 4T` token extensions.

## 1. Method Summary

`WSD-BranchOpt` (`sim.py`) trains a single horizon-independent stable plateau trunk at $\eta_{\max}$ and branches short `1 - sqrt` cooldown trajectories ($\rho_{\text{decay}} = 10\%$) whenever a release checkpoint is needed (`0.9T -> 1.0T`, `1.8T -> 2.0T`, `3.6T -> 4.0T`), eliminating both Fixed-Horizon Cosine scratch re-runs (`7.00T`) and Cyclic Restart re-heating shocks.

## 2. Verified Quantitative Results (`sim.py`, `1T -> 2T -> 4T`)

### A. Continual-Pretraining Extension Ladder

| Method | Total Compute | Savings vs Cosine | Loss @ 1T | Loss @ 2T | Loss @ 4T |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`WSD-BranchOpt` (`1-sqrt`, $\rho=10\%$)** | **4.30T** | **38.57% (1.63x)** | **2.39776** | **2.24252** | **2.11700** |
| Fixed-Horizon Cosine (Scratch Re-Runs) | 7.00T | 0.00% | 2.50242 | 2.33271 | 2.19322 |
| Cyclic Restart (Cosine Re-Warmup) | 4.00T | 42.86% | 2.50242 | 2.35548 | 2.22048 |
| Too-Short 1% Decay ($\rho=1\%$) | 4.03T | 42.43% | 2.43549 | 2.28215 | 2.15407 |

### B. Cooldown Shape & Decay Fraction Ablation @ 4T
- **Cooldown Shape ($\rho = 10\%$):** **`1-sqrt` (`2.11819`)** < `cosine` (`2.12036`) < `linear` (`2.12107`).
- **U-Shaped $\rho_{\text{decay}}$ Sweep (`1-sqrt`):** `1%` (`2.15407`, valley `0.07154`) $\to$ `5%` (`2.12411`) $\to$ **`10%` (`2.11819`, optimal)** $\to$ `20%` (`2.12088`) $\to$ `50%` (`2.15375`, river `0.49094`).

## 3. Lean 4 Theorem Inventory (`proofs.lean`)

9 pure Lean 4 core theorems (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `wsd_plateau_horizon_independence`
2. `wsd_cumulative_lr_area_bound`
3. `continual_extension_two_stage_savings`
4. `continual_extension_three_stage_savings`
5. `concrete_1t_2t_4t_savings_exact`
6. `optimal_decay_window_monotonicity`
7. `decay_fraction_plateau_tradeoff`
8. `too_short_decay_residual_lower_bound`
9. `wsd_plateau_exploration_dominance`

## 4. Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/wsd-warmup-stable-decay-lr-sched
python3 sim.py
python3 verify.py
python3 -m pytest -q
/home/spark/.elan/bin/lean proofs.lean
```
