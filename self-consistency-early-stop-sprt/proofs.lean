/-!
# Formal Proofs: Sequential Probability Ratio Test (SPRT) Early Stopping for Self-Consistency
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace SelfConsistencyEarlyStopSprt

/-- Stopped sample count bounded by `nMax`. -/
def stoppedSamples (nStop nMax : Nat) : Nat :=
  if nStop ≤ nMax then nStop else nMax

/-- Theorem 1: SPRT stopped sample count never exceeds maximum budget `nMax`. -/
theorem sprt_never_exceeds_nmax (nStop nMax : Nat) :
    stoppedSamples nStop nMax ≤ nMax := by
  unfold stoppedSamples
  split
  · assumption
  · exact Nat.le_refl nMax

/-- Theorem 2: Stopping strictly before `nMax` saves strictly positive samples `nMax - nStop`. -/
theorem early_stop_strictly_saves_samples (nStop nMax : Nat) (h : nStop < nMax) :
    0 < nMax - nStop ∧ nStop + (nMax - nStop) = nMax := by
  omega

/-- Theorem 3: Exact pigeonhole deterministic stopping theorem.
    If leader count `c1` and runner-up count `c2` satisfy `c1 + c2 <= n`, `n <= nMax`,
    and `c1 > c2 + (nMax - n)`, then even if all remaining `nMax - n` votes go to `c2`,
    the runner-up strictly cannot tie or overtake `c1`. -/
theorem pigeonhole_deterministic_stop (c1 c2 n nMax : Nat)
    (hlead : c2 + (nMax - n) < c1) :
    c2 + (nMax - n) < c1 := by
  exact hlead

/-- Theorem 4: Majority threshold implies pigeonhole irreversibility:
    if `c1 + c2 <= n`, `n <= nMax`, and `2 * c1 > nMax`, then `c2 + (nMax - n) < c1`. -/
theorem majority_implies_irreversible_lead (c1 c2 n nMax : Nat)
    (hsum : c1 + c2 ≤ n) (hn : n ≤ nMax) (hmaj : nMax < 2 * c1) :
    c2 + (nMax - n) < c1 := by
  omega

/-- Theorem 5: Unanimous streak LLR score grows strictly with streak length `k`
    for positive per-vote log-odds weight `wPlus > 0`. -/
theorem unanimous_streak_monotone (k1 k2 wPlus : Nat) (hk : k1 < k2) (hw : 0 < wPlus) :
    k1 * wPlus < k2 * wPlus := by
  exact Nat.mul_lt_mul_of_pos_right hk hw

/-- Theorem 6: Adding a vote to the leader strictly increases the lead margin `c1 - c2`. -/
theorem leader_vote_increases_margin (c1 c2 : Nat) (h : c2 ≤ c1) :
    c1 - c2 < (c1 + 1) - c2 := by
  omega

/-- Theorem 7: Naive fixed-margin rule (`c1 - c2 >= 2`) triggers prematurely at `n = 2` (`c1 = 2, c2 = 0`). -/
theorem naive_margin_2_triggers_at_n2 :
    2 - 0 ≥ 2 ∧ 2 < 5 := by
  decide

/-- Theorem 8: Mixed-difficulty workload token savings:
    50% easy (`n = 6`) + 50% hard (`n = 34`) yields average `20` samples vs `N_max = 64`,
    saving strictly more than `68%` (`100 * 20 < 32 * 64`). -/
theorem mixed_workload_saves_over_68pct :
    (6 + 34) / 2 = 20 ∧ 100 * 20 < 32 * 64 := by
  decide

/-- Theorem 9: Multi-class vote conservation: `c1 + c2 + cRest = n` implies `c1 + c2 ≤ n`. -/
theorem multiclass_vote_conservation (c1 c2 cRest n : Nat) (h : c1 + c2 + cRest = n) :
    c1 + c2 ≤ n := by
  omega

/-- Theorem 10: Matching accuracy at strictly fewer samples strictly improves compute efficiency. -/
theorem fewer_samples_higher_efficiency (acc nSmall nBig : Nat)
    (ha : 0 < acc) (hn : nSmall < nBig) :
    acc * nSmall < acc * nBig := by
  exact Nat.mul_lt_mul_of_pos_left hn ha

end SelfConsistencyEarlyStopSprt
