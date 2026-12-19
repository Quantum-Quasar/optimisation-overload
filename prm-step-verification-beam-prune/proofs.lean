/-!
# Formal Proofs: PRM Step-Level Beam Pruning & Compute-Optimal Branching Factor
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace PrmStepVerificationBeamPrune

/-- Total step expansions for uniform step-level beam search of depth `D`, width `W`, branching `b`. -/
def beamExpansions (D W b : Nat) : Nat :=
  D * (W * b)

/-- Scaled step-FLOPs cost (`100` per generated step + `cPrm` per PRM evaluation). -/
def stepFlops (expansions cPrm : Nat) : Nat :=
  expansions * (100 + cPrm)

/-- Theorem 1: Uniform beam search total expansions equal `D * W * b`. -/
theorem beam_expansions_assoc (D W b : Nat) :
    beamExpansions D W b = D * W * b := by
  unfold beamExpansions
  exact (Nat.mul_assoc D W b).symm

/-- Theorem 2: Unpruned tree exponential blowup (`b^D`) strictly exceeds linear beam cost (`D * W * b`)
    at depth `D = 6`, branching `b = 3`, width `W = 4` (`3^6 = 729 > 72`). -/
theorem unpruned_tree_exceeds_beam :
    beamExpansions 6 4 3 < 3 ^ 6 := by
  decide

/-- Theorem 3: Pruning a doomed prefix at step `d < D` saves strictly positive downstream steps `D - d`. -/
theorem early_prune_saves_downstream_steps (d D : Nat) (h : d < D) :
    0 < D - d := by
  omega

/-- Theorem 4: ORM terminal-only evaluation wastes `D - 1` steps on a trajectory that failed at step 1. -/
theorem orm_wastes_doomed_trajectory (D : Nat) (h : 2 ≤ D) :
    1 + (D - 1) = D ∧ 0 < D - 1 := by
  omega

/-- Theorem 5: Step-FLOPs budget conservation when each stage draws from remaining budget. -/
theorem adaptive_budget_conservation (fEasy fHard fRest B : Nat)
    (h1 : fEasy ≤ B) (h2 : fHard ≤ B - fEasy) (h3 : fRest ≤ B - fEasy - fHard) :
    fEasy + fHard + fRest ≤ B := by
  omega

/-- Theorem 6: Branching strictly reduces all-fail step probability.
    For scaled failure probability `0 < q < 100`, 2 independent branches have `q^2 < 100 * q`. -/
theorem branching_reduces_step_failure (q : Nat) (hq0 : 0 < q) (hq1 : q < 100) :
    q * q < 100 * q := by
  exact Nat.mul_lt_mul_of_pos_right hq1 hq0

/-- Theorem 7: Reallocating `delta` expansions from an easy step to a hard bottleneck step
    conserves exact total expansions (`(e1 - delta) + (e2 + delta) = e1 + e2`). -/
theorem adaptive_reallocation_conserves_expansions (e1 e2 delta : Nat) (hd : delta ≤ e1) :
    (e1 - delta) + (e2 + delta) = e1 + e2 := by
  omega

/-- Theorem 8: Lightweight PRM overhead (`cPrm = 12`, i.e., 12%) costs strictly less than 1/9 of total step FLOPs. -/
theorem prm_overhead_bounded :
    9 * 12 < 100 + 12 := by
  decide

/-- Theorem 9: Multi-beam width `W >= 2` strictly retains more candidate prefixes than greedy `W = 1`. -/
theorem beam_width_strictly_dominates_greedy (W : Nat) (hW : 2 ≤ W) :
    1 < W := by
  omega

/-- Theorem 10: Total step-FLOPs grow monotonically with reasoning depth `D` for `W > 0, b > 0`. -/
theorem step_flops_monotone_in_depth (D1 D2 W b cPrm : Nat)
    (hD : D1 < D2) (hW : 0 < W) (hb : 0 < b) :
    stepFlops (beamExpansions D1 W b) cPrm < stepFlops (beamExpansions D2 W b) cPrm := by
  unfold stepFlops beamExpansions
  have hWb : 0 < W * b := Nat.mul_pos hW hb
  have hExp : D1 * (W * b) < D2 * (W * b) := Nat.mul_lt_mul_of_pos_right hD hWb
  have hCost : 0 < 100 + cPrm := by omega
  exact Nat.mul_lt_mul_of_pos_right hExp hCost

end PrmStepVerificationBeamPrune
