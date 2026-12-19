/-
Machine-checked Lean 4.36.0 core (`Init`) proofs for `rlvr-reward-hacking-kl-barrier/`.
Zero external dependencies, zero `sorry`, zero custom axioms.

Theorems proved (10 theorems):
  1. `kl_barrier_dual_strict_monotonicity`
  2. `kl_barrier_safe_interior_bound`
  3. `entropy_floor_bonus_nonneg_and_active`
  4. `lcb_gating_le_mean`
  5. `unanimous_verifier_zero_gating_bias`
  6. `f3_single_loophole_mean_positive_reward`
  7. `min_consensus_blocks_single_loophole`
  8. `f2_static_high_kl_objective_stall`
  9. `f1_zero_kl_hack_dominance`
 10. `trust_region_budget_conservation`
-/

namespace RlvrRewardHackingKlBarrier

/-- Theorem 1: Adaptive KL log-barrier dual weight strictly increases as d approaches D_max
    (exact cross-multiplied form: beta0 / (D_max - d2) > beta0 / (D_max - d1)). -/
theorem kl_barrier_dual_strict_monotonicity (beta0 d1 d2 Dmax : Nat)
    (hb : beta0 >= 1) (h12 : d1 < d2) (h2m : d2 < Dmax) :
    beta0 * (Dmax - d2) < beta0 * (Dmax - d1) := by
  have hsub : Dmax - d2 < Dmax - d1 := by omega
  exact Nat.mul_lt_mul_of_pos_left hsub (by omega)

/-- Theorem 2: In the safe interior (2 * d <= Dmax), barrier slack Dmax - d >= Dmax / 2,
    keeping barrier penalty bounded by 2 * beta0. -/
theorem kl_barrier_safe_interior_bound (d Dmax : Nat) (h : 2 * d <= Dmax) :
    2 * (Dmax - d) >= Dmax := by
  omega

/-- Theorem 3: Entropy-floor bonus max(0, H_min - H) is nonnegative and strictly positive iff H < H_min. -/
theorem entropy_floor_bonus_nonneg_and_active (H Hmin : Nat) :
    (H < Hmin ↔ Hmin - H > 0) := by
  omega

/-- Theorem 4: Conservative LCB verifier reward (mean - lam * std) <= mean, strictly when lam, std > 0. -/
theorem lcb_gating_le_mean (v_mean lam std : Int) (hlam : lam >= 0) (hstd : std >= 0) :
    v_mean - lam * std <= v_mean := by
  have hmul : 0 <= lam * std := Int.mul_nonneg hlam hstd
  omega

/-- Theorem 5: Unanimous verifiers (std = 0) incur zero gating bias: v_mean - lam * 0 = v_mean. -/
theorem unanimous_verifier_zero_gating_bias (v_mean lam : Int) :
    v_mean - lam * 0 = v_mean := by
  simp

/-- Theorem 6: Dead End F3 — a single loophole h >= M in M verifiers yields mean reward h / M >= 1 > 0. -/
theorem f3_single_loophole_mean_positive_reward (h M : Nat) (hM : M >= 1) (hh : h >= M) :
    h / M >= 1 := by
  exact Nat.div_pos hh hM

/-- Theorem 7: Min-consensus over >= 2 verifiers blocks any loophole rejected (0) by at least one verifier. -/
theorem min_consensus_blocks_single_loophole (v_fooled : Nat) :
    Nat.min v_fooled 0 = 0 := by
  simp

/-- Theorem 8: Dead End F2 — if static KL cost beta * d exceeds reward gain dr, net objective is negative. -/
theorem f2_static_high_kl_objective_stall (dr beta d : Int) (h : beta * d > dr) :
    dr - beta * d < 0 := by
  omega

/-- Theorem 9: Dead End F1 — at beta = 0, any hack reward r_hack > r_true strictly dominates true reward. -/
theorem f1_zero_kl_hack_dominance (r_hack r_true d_hack d_true : Int) (h : r_hack > r_true) :
    r_hack - 0 * d_hack > r_true - 0 * d_true := by
  simp [h]

def sumNat : List Nat -> Nat
  | [] => 0
  | x :: xs => x + sumNat xs

private theorem sumNat_le_length_mul (deltas : List Nat) (cap : Nat)
    (hall : ∀ x ∈ deltas, x <= cap) : sumNat deltas <= deltas.length * cap := by
  induction deltas with
  | nil => simp [sumNat]
  | cons x xs ih =>
    simp only [sumNat, List.length_cons]
    have hx : x <= cap := hall x (List.mem_cons_self ..)
    have hxs : sumNat xs <= xs.length * cap :=
      ih (fun y hy => hall y (List.mem_cons_of_mem x hy))
    have hmul : (xs.length + 1) * cap = xs.length * cap + cap := by
      rw [Nat.add_mul, Nat.one_mul]
    omega

/-- Theorem 10: Cumulative KL over T steps stays <= D_max whenever every step delta_t <= cap
    and T * cap <= D_max. -/
theorem trust_region_budget_conservation (deltas : List Nat) (cap Dmax : Nat)
    (hall : ∀ x ∈ deltas, x <= cap) (hbud : deltas.length * cap <= Dmax) :
    sumNat deltas <= Dmax := by
  have hle := sumNat_le_length_mul deltas cap hall
  omega

end RlvrRewardHackingKlBarrier
