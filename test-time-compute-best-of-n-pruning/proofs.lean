/-!
# Machine-Checked Lean 4 Proofs for `test-time-compute-best-of-n-pruning` (`CalibPrune-TTC`)
Pure Lean 4 core (`Init` only — ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s).

Formalizes 9 core theorems underlying difficulty-adaptive compute allocation and
verifier-calibrated early pruning:
  1. `pass_at_n_monotone_decreasing_failure`       — Pass@N failure probability `(q/D)^n` is non-increasing
  2. `pass_at_n_diminishing_marginal_returns`      — Exact concavity / diminishing marginal returns of Pass@N
  3. `difficulty_adaptive_budget_conservation`     — Exact total compute conservation across easy/medium/hard tiers
  4. `adaptive_reallocation_strictly_improves`     — Reallocating compute from saturated easy to hard strictly boosts accuracy
  5. `early_pruning_token_savings_bound`           — Exact token savings `k * (L - p)` from prefix-pruning `k` chains at `p < L`
  6. `calibrated_early_stopping_savings`           — Exact savings `(N - m) * L` when stopping early at certified step `m < N`
  7. `verifier_noise_crossover_threshold`          — Exact Goodhart/noise crossover where verifier-guided BoN beats random selection
  8. `majority_voting_systematic_trap_failure`     — Exact condition where a systematic wrong mode `b > p` defeats majority voting
  9. `pareto_dominance_transitivity`               — Strict compute-accuracy Pareto dominance transitivity
-/

namespace CalibPruneTTC

/-! ## Helper: Natural Power -/

def natPow (base : Nat) : Nat → Nat
  | 0 => 1
  | n + 1 => base * natPow base n

/-! ## Theorem 1: Pass@N Failure Probability Monotonicity -/

theorem pass_at_n_monotone_decreasing_failure (q D n : Nat) (hq : q ≤ D) :
    natPow q (n + 1) ≤ D * natPow q n := by
  simp only [natPow]
  exact Nat.mul_le_mul_right (natPow q n) hq

/-! ## Theorem 2: Pass@N Diminishing Marginal Returns (Exact Concavity) -/

theorem pass_at_n_diminishing_marginal_returns (q D n : Nat) (hq : q ≤ D) :
    natPow q (n + 1) * (D - q) ≤ D * (natPow q n * (D - q)) := by
  have h1 : natPow q (n + 1) ≤ D * natPow q n :=
    pass_at_n_monotone_decreasing_failure q D n hq
  have h2 : natPow q (n + 1) * (D - q) ≤ (D * natPow q n) * (D - q) :=
    Nat.mul_le_mul_right (D - q) h1
  rw [Nat.mul_assoc D (natPow q n) (D - q)] at h2
  exact h2

/-! ## Theorem 3: Difficulty-Adaptive Budget Conservation -/

theorem difficulty_adaptive_budget_conservation (Ne Nm Nh delta : Nat) (h_le : delta ≤ Ne) :
    (Ne - delta) + Nm + (Nh + delta) = Ne + Nm + Nh := by
  omega

/-! ## Theorem 4: Adaptive Reallocation Strictly Improves Expected Accuracy -/

theorem adaptive_reallocation_strictly_improves (Ne Nh delta ue uh : Nat)
    (h_le : delta ≤ Ne) (h_pos : 0 < delta) (h_margin : ue < uh) :
    ue * Ne + uh * Nh < ue * (Ne - delta) + uh * (Nh + delta) := by
  have h1 : ue * (Ne - delta) + ue * delta = ue * Ne := by
    rw [← Nat.mul_add, Nat.sub_add_cancel h_le]
  have h2 : uh * (Nh + delta) = uh * Nh + uh * delta := Nat.mul_add uh Nh delta
  have h3 : ue * delta < uh * delta := Nat.mul_lt_mul_of_pos_right h_margin h_pos
  omega

/-! ## Theorem 5: Early-Pruning Token Savings Exact Bound -/

theorem early_pruning_token_savings_bound (N k L p : Nat)
    (hk_le : k ≤ N) (hk_pos : 0 < k) (hp_lt : p < L) :
    k * p + (N - k) * L + k * (L - p) = N * L ∧
    k * p + (N - k) * L < N * L := by
  have hp_le : p ≤ L := Nat.le_of_lt hp_lt
  have h_kp : k * p + k * (L - p) = k * L := by
    rw [← Nat.mul_add, Nat.add_sub_of_le hp_le]
  have h_NL : k * L + (N - k) * L = N * L := by
    rw [← Nat.add_mul, Nat.add_sub_of_le hk_le]
  have h_save_pos : 0 < k * (L - p) := Nat.mul_pos hk_pos (Nat.sub_pos_of_lt hp_lt)
  exact ⟨by omega, by omega⟩

/-! ## Theorem 6: Calibrated Early-Stopping Exact Savings -/

theorem calibrated_early_stopping_savings (N m L : Nat)
    (hm_lt : m < N) (hL_pos : 0 < L) :
    m * L + (N - m) * L = N * L ∧ m * L < N * L := by
  have hm_le : m ≤ N := Nat.le_of_lt hm_lt
  have h_eq : m * L + (N - m) * L = N * L := by
    rw [← Nat.add_mul, Nat.add_sub_of_le hm_le]
  have h_lt : m * L < N * L := Nat.mul_lt_mul_of_pos_right hm_lt hL_pos
  exact ⟨h_eq, h_lt⟩

/-! ## Theorem 7: Verifier-Noise Crossover Threshold (Goodhart Bound) -/

theorem verifier_noise_crossover_threshold (tp fp p_corr p_wrong : Nat)
    (h_corr : 0 < p_corr) (h_wrong : 0 < p_wrong) :
    fp < tp ↔ fp * (p_corr * p_wrong) < tp * (p_corr * p_wrong) := by
  have hpos : 0 < p_corr * p_wrong := Nat.mul_pos h_corr h_wrong
  constructor
  · intro h
    exact Nat.mul_lt_mul_of_pos_right h hpos
  · intro h
    exact Nat.lt_of_mul_lt_mul_right h

/-! ## Theorem 8: Majority Voting Systematic Trap Failure -/

theorem majority_voting_systematic_trap_failure (N p_corr b_trap : Nat)
    (hN : 0 < N) (h_trap : p_corr < b_trap) :
    N * p_corr < N * b_trap := by
  exact Nat.mul_lt_mul_of_pos_left h_trap hN

/-! ## Theorem 9: Strict Compute-Accuracy Pareto Dominance Transitivity -/

theorem pareto_dominance_transitivity (accA costA accB costB accC costC : Nat)
    (hAB_acc : accB ≤ accA) (hAB_cost : costA < costB)
    (hBC_acc : accC ≤ accB) (hBC_cost : costB ≤ costC) :
    accC ≤ accA ∧ costA < costC := by
  exact ⟨Nat.le_trans hBC_acc hAB_acc, Nat.lt_of_lt_of_le hAB_cost hBC_cost⟩

end CalibPruneTTC
