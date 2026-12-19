# Proofs: Optimal Compute Allocation for Best-of-N, PRM-Weighted Voting & Self-Refinement

All 10 theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms).

## 1. Fixed-FLOPs Budget Conservation (Theorems 1, 8, 9)
With normalized generator cost $1.0$ and lightweight PRM scoring cost $c_{\text{prm}} = 0.15$ ($< 1/6$ of per-sample compute; `prm_overhead_under_one_sixth`), a fixed budget $B$ yields $N = \lfloor B / (1 + c_{\text{prm}}) \rfloor$ scored samples (`budget_32_prm_fits_27`). In `Adaptive-Hybrid-Refine-Vote`, allocating refinement and extra-sample budgets from the exact residual $B - F_{\text{probe}}$ guarantees zero budget violations (`hybrid_budget_conservation`).

## 2. Why PRM-Weighted Voting Beats Unweighted Majority & Pure Argmax (Theorems 2, 3, 6)
- **Wrong-Mode Dominance (D1 failure):** When a distractor answer has higher mode frequency than the correct answer ($p_{\text{wrong-mode}} > p_{\text{correct}}$), unweighted majority voting converges to 0% accuracy as $N \to \infty$. Temperature-calibrated PRM weighting $\sum_{i: y_i=a} \exp(s_i / \tau)$ recovers the correct answer whenever $k_C w_C > k_W w_W$ even when $k_C < k_W$ (`weighted_vote_dominates_unweighted`).
- **Goodhart Spike Hijacking (D2 failure):** Under a false-positive reward-hacking rate $\rho > 0$, the expected number of spurious spikes grows monotonically as $N \rho$ (`goodhart_spikes_grow_with_n`), causing pure `argmax_i s_i` to select a single outlier. Aggregating mass across agreeing traces amortizes isolated Goodhart spikes.

## 3. Adaptive Early Stopping & Hybrid Refinement (Theorems 4, 5, 7, 10)
Stopping early on high-consensus easy problems after $N_1 < N$ probe samples strictly saves FLOPs (`early_stop_strictly_saves_flops`), while redirecting residual budget on low-consensus hard problems into PRM-guided refinement strictly increases correct vote mass (`refinement_adds_correct_mass`) and accuracy-per-FLOP efficiency (`efficiency_monotone_in_accuracy`).
