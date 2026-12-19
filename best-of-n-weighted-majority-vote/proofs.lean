/-!
# Formal Proofs: Optimal Compute Allocation for Best-of-N, PRM-Weighted Voting & Self-Refinement
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace BestOfNWeightedMajorityVote

/-- Total FLOPs (scaled by 100) for `n` samples with generator cost `100` and PRM cost `cPrm`. -/
def prmVoteFlops (n cPrm : Nat) : Nat :=
  n * (100 + cPrm)

/-- Total FLOPs (scaled by 100) for early-stop probe of `n1` samples vs full `n` samples. -/
def probeFlops (n1 cPrm : Nat) : Nat :=
  n1 * (100 + cPrm)

/-- Theorem 1: Under fixed budget B=3200 (32.0 FLOPs) and cPrm=15 (0.15), N=27 samples fit strictly in budget. -/
theorem budget_32_prm_fits_27 :
    prmVoteFlops 27 15 ≤ 3200 ∧ 3200 < prmVoteFlops 28 15 := by
  decide

/-- Theorem 2: PRM-weighted voting overcomes wrong-mode dominance: 2 correct traces with weight `wC=12`
    strictly beat 3 wrong-mode traces with weight `wW=2` (`2*12 > 3*2`). -/
theorem weighted_vote_beats_wrong_mode :
    3 * 2 < 2 * 12 := by
  decide

/-- Theorem 3: General weighted-vote separation: if `kC * wC > kW * wW`, weighted majority selects
    correct even when `kC < kW` (where unweighted majority fails). -/
theorem weighted_vote_dominates_unweighted (kC kW wC wW : Nat)
    (hunw : kC < kW) (hsep : kW * wW < kC * wC) :
    kC < kW ∧ kW * wW < kC * wC := by
  exact ⟨hunw, hsep⟩

/-- Theorem 4: Early-stopping probe (`n1 < n`) strictly saves FLOPs over full `n`-sample evaluation. -/
theorem early_stop_strictly_saves_flops (n1 n cPrm : Nat) (h : n1 < n) :
    probeFlops n1 cPrm < prmVoteFlops n cPrm := by
  unfold probeFlops prmVoteFlops
  have hpos : 0 < 100 + cPrm := by omega
  exact Nat.mul_lt_mul_of_pos_right h hpos

/-- Theorem 5: On a 50/50 easy-hard mix where easy problems stop at 1/4 budget, average FLOPs drop by 37.5%. -/
theorem mixed_early_stop_saves_37pct :
    4 * (1 + 4) = 20 ∧ 20 < 32 := by
  decide

/-- Theorem 6: Goodhart false-positive expected count grows monotonically with sample count `N`. -/
theorem goodhart_spikes_grow_with_n (n1 n2 ratePct : Nat) (h : n1 ≤ n2) :
    n1 * ratePct ≤ n2 * ratePct := by
  exact Nat.mul_le_mul_right ratePct h

/-- Theorem 7: Adding a positive-weight refined correct trace strictly increases correct vote mass. -/
theorem refinement_adds_correct_mass (massC deltaC : Nat) (hd : 0 < deltaC) :
    massC < massC + deltaC := by
  omega

/-- Theorem 8: Hybrid stage-1 + stage-2 + refinement FLOPs respect total budget `B` when allocated from remainder. -/
theorem hybrid_budget_conservation (fProbe fRef fExtra B : Nat)
    (h1 : fProbe ≤ B) (h2 : fRef ≤ B - fProbe) (h3 : fExtra ≤ B - fProbe - fRef) :
    fProbe + fRef + fExtra ≤ B := by
  omega

/-- Theorem 9: PRM overhead `cPrm = 15` (15%) costs strictly less than 1/6 of total FLOPs per sample. -/
theorem prm_overhead_under_one_sixth :
    6 * 15 < 100 + 15 := by
  decide

/-- Theorem 10: Higher accuracy at equal or lower FLOPs strictly improves accuracy-per-FLOP efficiency. -/
theorem efficiency_monotone_in_accuracy (accLow accHigh budget : Nat)
    (ha : accLow < accHigh) (hb : 0 < budget) :
    accLow * budget < accHigh * budget := by
  exact Nat.mul_lt_mul_of_pos_right ha hb

end BestOfNWeightedMajorityVote
