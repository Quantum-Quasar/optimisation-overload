/-!
# Formal Proofs: CFG Distillation + Interval-Limited CFG (2x NFE Reduction)
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace DiffusionCfgDistillHalfNfe

/-- Full-schedule dual-pass CFG NFE for `S` sampling steps. -/
def fullCfgNfe (S : Nat) : Nat :=
  2 * S

/-- Interval-limited CFG NFE for `S` steps where `active <= S` steps use dual-pass CFG. -/
def intervalCfgNfe (S active : Nat) : Nat :=
  S + active

/-- Single-pass CFG-distilled student NFE for `S` sampling steps. -/
def distilledCfgNfe (S : Nat) : Nat :=
  S

/-- Theorem 1: CFG distillation cuts NFE by an exact factor of 2x (`2 * distilled = full`). -/
theorem distilled_exact_half_nfe (S : Nat) :
    2 * distilledCfgNfe S = fullCfgNfe S := by
  rfl

/-- Theorem 2: Exact NFE saved by CFG distillation is `S`. -/
theorem distilled_exact_nfe_saved (S : Nat) :
    fullCfgNfe S - distilledCfgNfe S = S := by
  unfold fullCfgNfe distilledCfgNfe
  omega

/-- Theorem 3: Interval-limited CFG strictly beats full-schedule CFG whenever `active < S`. -/
theorem interval_strictly_beats_full (S active : Nat) (h : active < S) :
    intervalCfgNfe S active < fullCfgNfe S := by
  unfold intervalCfgNfe fullCfgNfe
  omega

/-- Theorem 4: Distilled CFG strictly beats interval-limited CFG whenever `active >= 1`. -/
theorem distilled_strictly_beats_interval (S active : Nat) (h : 1 ≤ active) :
    distilledCfgNfe S < intervalCfgNfe S active := by
  unfold distilledCfgNfe intervalCfgNfe
  omega

/-- Theorem 5: Exact NFE saved by interval-limited CFG is `S - active`. -/
theorem interval_exact_nfe_saved (S active : Nat) (h : active ≤ S) :
    fullCfgNfe S - intervalCfgNfe S active = S - active := by
  unfold fullCfgNfe intervalCfgNfe
  omega

/-- Theorem 6: Concrete 50-step DiT with 50% mid-noise interval (`active = 25`) reduces NFE from 100 to 75. -/
theorem dit50_interval_nfe_75 :
    fullCfgNfe 50 = 100 ∧ intervalCfgNfe 50 25 = 75 ∧ distilledCfgNfe 50 = 50 := by
  decide

/-- Theorem 7: At guidance scale `w = 1`, CFG formula reduces algebraically to conditional score (`u + 1*(c - u) = c`). -/
theorem cfg_w1_exact_identity (u c : Nat) (h : u ≤ c) :
    u + 1 * (c - u) = c := by
  omega

/-- Theorem 8: Halving steps doubles step size `dt`, quadrupling quadratic discretization error `(2*dt)^2 = 4*dt^2`. -/
theorem naive_half_steps_quadruples_error (dt : Nat) :
    (2 * dt) * (2 * dt) = 4 * (dt * dt) := by
  have h1 : (2 * dt) * (2 * dt) = 2 * (dt * (2 * dt)) := Nat.mul_assoc 2 dt (2 * dt)
  have h2 : dt * (2 * dt) = 2 * (dt * dt) := by
    rw [← Nat.mul_assoc, Nat.mul_comm dt 2, Nat.mul_assoc]
  rw [h1, h2, ← Nat.mul_assoc 2 2 (dt * dt)]

/-- Theorem 9: Interval CFG NFE is monotone in the number of active CFG steps. -/
theorem interval_nfe_monotone (S a1 a2 : Nat) (h : a1 ≤ a2) :
    intervalCfgNfe S a1 ≤ intervalCfgNfe S a2 := by
  unfold intervalCfgNfe
  omega

/-- Theorem 10: Interval CFG never exceeds full CFG NFE when `active <= S`. -/
theorem interval_le_full (S active : Nat) (h : active ≤ S) :
    intervalCfgNfe S active ≤ fullCfgNfe S := by
  unfold intervalCfgNfe fullCfgNfe
  omega

end DiffusionCfgDistillHalfNfe
