/-
  proofs.lean — Machine-Checked Lean 4 Core Proofs for `chinchilla-inference-aware-overtrain/`.
  Pure Lean 4 core (`Init` only — zero external dependencies, complete proofs, zero axioms).

  Formalizes and machine-checks 10 non-trivial theorems for Inference-Amortized
  Overtraining Scaling Laws (`InfAware-Chinchilla`):
    1. `lifecycle_compute_decomposition`:
       Exact lifecycle compute identity: 6 * N * D + 2 * N * D_inf = 2 * N * (3 * D + D_inf).
    2. `chinchilla_recovery_at_zero_demand`:
       At D_inf = 0, total lifecycle compute reduces identically to training-only Chinchilla
       compute 6 * N * D, preserving training-only optimality.
    3. `overtraining_breakeven_serving_volume`:
       Exact cleared-denominator break-even serving volume D_inf*: an overtrained model
       (N2 < N1, D2 > D1) strictly beats (N1, D1) whenever D_inf * (N1 - N2) > 3 * (N2*D2 - N1*D1).
    4. `overtraining_strictly_worse_below_breakeven`:
       Below the break-even volume D_inf*, overtraining incurs strictly higher lifecycle compute.
    5. `overtraining_dominance_preserved_above_breakeven`:
       Once D_inf0 exceeds D_inf*, overtraining remains strictly superior for all D_inf >= D_inf0.
    6. `optimal_N_monotone_nonincreasing_in_Dinf`:
       Revealed-preference / supermodularity theorem: if (N1, D1) minimizes lifecycle compute
       at D_inf1 and (N2, D2) minimizes it at D_inf2 > D_inf1, then necessarily N2 <= N1.
    7. `strict_optimal_N_reduction_under_higher_demand`:
       Under strictly higher serving demand D_inf2 > D_inf1 and distinct optima N2 != N1,
       optimal model size strictly decreases: N2 < N1.
    8. `iso_loss_smaller_N_implies_larger_overtrain_ratio`:
       On an iso-loss contour where N2 < N1 forces D1 < D2, the overtraining ratio D/N
       strictly increases in cleared-denominator form: D1 * N2 < D2 * N1.
    9. `lifecycle_compute_gap_strictly_grows_with_demand`:
       For N2 < N1, increasing serving demand D_inf1 < D_inf2 strictly increases the
       inference compute advantage of the smaller overtrained model.
   10. `training_amortization_within_1_over_m`:
       Training compute 6 * N * D is at most 1/m of inference compute 2 * N * D_inf
       whenever 3 * m * D <= D_inf.
-/

namespace InfAwareChinchilla

/-- Total lifecycle FLOPs: `C_tot(N, D, D_inf) = 6 * N * D + 2 * N * D_inf`. -/
def lifecycleCompute (N D D_inf : Nat) : Nat :=
  6 * N * D + 2 * N * D_inf

-- ============================================================================
-- Theorems 1–2: Lifecycle Compute Decomposition & Chinchilla Recovery
-- ============================================================================

/-- Theorem 1 (Total Lifecycle Compute Decomposition):
    Total lifecycle compute factors cleanly as `2 * N * (3 * D + D_inf)`. -/
theorem lifecycle_compute_decomposition (N D D_inf : Nat) :
    lifecycleCompute N D D_inf = 2 * N * (3 * D + D_inf) := by
  unfold lifecycleCompute
  rw [Nat.mul_add]
  have h1 : 2 * N * (3 * D) = 6 * N * D := by
    rw [← Nat.mul_assoc, Nat.mul_comm (2 * N) 3, ← Nat.mul_assoc]
  rw [h1]

/-- Theorem 2 (Exact Chinchilla Recovery at D_inf = 0):
    When serving demand `D_inf = 0`, `lifecycleCompute N D 0 = 6 * N * D`, and any
    training-optimal pair `(N_c, D_c)` remains globally lifecycle-optimal. -/
theorem chinchilla_recovery_at_zero_demand (N_c D_c N D : Nat)
    (hTrainOpt : 6 * N_c * D_c <= 6 * N * D) :
    lifecycleCompute N_c D_c 0 = 6 * N_c * D_c ∧
    lifecycleCompute N_c D_c 0 <= lifecycleCompute N D 0 := by
  unfold lifecycleCompute
  omega

-- ============================================================================
-- Theorems 3–5: Exact Overtraining Break-Even Serving Volume D_inf*
-- ============================================================================

/-- Theorem 3 (Break-Even Serving Volume D_inf* — Sufficient & Exact):
    Comparing baseline `(N1, D1)` vs. smaller overtrained model `(N2, D2)` with `N2 < N1`
    and `N1 * D1 <= N2 * D2`, overtraining strictly reduces total lifecycle compute
    whenever `3 * (N2 * D2 - N1 * D1) < D_inf * (N1 - N2)`. -/
theorem overtraining_breakeven_serving_volume
    (N1 D1 N2 D2 D_inf : Nat)
    (hN  : N2 < N1)
    (hTr : N1 * D1 <= N2 * D2)
    (hBE : 3 * (N2 * D2 - N1 * D1) < D_inf * (N1 - N2)) :
    lifecycleCompute N2 D2 D_inf < lifecycleCompute N1 D1 D_inf := by
  unfold lifecycleCompute
  have h1 : 6 * N2 * D2 = 6 * (N2 * D2) := Nat.mul_assoc 6 N2 D2
  have h2 : 6 * N1 * D1 = 6 * (N1 * D1) := Nat.mul_assoc 6 N1 D1
  have h3 : 2 * N1 * D_inf = 2 * (D_inf * N1) := by
    rw [Nat.mul_assoc, Nat.mul_comm N1 D_inf]
  have h4 : 2 * N2 * D_inf = 2 * (D_inf * N2) := by
    rw [Nat.mul_assoc, Nat.mul_comm N2 D_inf]
  have hSubN : D_inf * (N1 - N2) = D_inf * N1 - D_inf * N2 := Nat.mul_sub_left_distrib D_inf N1 N2
  have hLeInf : D_inf * N2 <= D_inf * N1 := Nat.mul_le_mul_left D_inf (Nat.le_of_lt hN)
  omega

/-- Theorem 4 (Below Break-Even, Overtraining Strictly Regresses):
    Whenever serving demand lies below break-even (`D_inf * (N1 - N2) < 3 * (N2*D2 - N1*D1)`),
    overtraining incurs strictly higher total lifecycle compute than `(N1, D1)`. -/
theorem overtraining_strictly_worse_below_breakeven
    (N1 D1 N2 D2 D_inf : Nat)
    (hN  : N2 < N1)
    (hTr : N1 * D1 <= N2 * D2)
    (hLo : D_inf * (N1 - N2) < 3 * (N2 * D2 - N1 * D1)) :
    lifecycleCompute N1 D1 D_inf < lifecycleCompute N2 D2 D_inf := by
  unfold lifecycleCompute
  have h1 : 6 * N2 * D2 = 6 * (N2 * D2) := Nat.mul_assoc 6 N2 D2
  have h2 : 6 * N1 * D1 = 6 * (N1 * D1) := Nat.mul_assoc 6 N1 D1
  have h3 : 2 * N1 * D_inf = 2 * (D_inf * N1) := by
    rw [Nat.mul_assoc, Nat.mul_comm N1 D_inf]
  have h4 : 2 * N2 * D_inf = 2 * (D_inf * N2) := by
    rw [Nat.mul_assoc, Nat.mul_comm N2 D_inf]
  have hSubN : D_inf * (N1 - N2) = D_inf * N1 - D_inf * N2 := Nat.mul_sub_left_distrib D_inf N1 N2
  have hLeInf : D_inf * N2 <= D_inf * N1 := Nat.mul_le_mul_left D_inf (Nat.le_of_lt hN)
  omega

/-- Theorem 5 (Dominance Preserved for All Serving Volumes Above Break-Even):
    If overtraining beats `(N1, D1)` at `D_inf0`, it remains strictly better for every
    larger serving volume `D_inf >= D_inf0`. -/
theorem overtraining_dominance_preserved_above_breakeven
    (N1 D1 N2 D2 D_inf0 D_inf : Nat)
    (hN   : N2 < N1)
    (hTr  : N1 * D1 <= N2 * D2)
    (hBE0 : 3 * (N2 * D2 - N1 * D1) < D_inf0 * (N1 - N2))
    (hGe  : D_inf0 <= D_inf) :
    lifecycleCompute N2 D2 D_inf < lifecycleCompute N1 D1 D_inf := by
  have hMono : D_inf0 * (N1 - N2) <= D_inf * (N1 - N2) := Nat.mul_le_mul_right (N1 - N2) hGe
  have hBE : 3 * (N2 * D2 - N1 * D1) < D_inf * (N1 - N2) := Nat.lt_of_lt_of_le hBE0 hMono
  exact overtraining_breakeven_serving_volume N1 D1 N2 D2 D_inf hN hTr hBE

-- ============================================================================
-- Theorems 6–7: Monotone & Strict Reduction in Optimal N* as D_inf Grows
-- ============================================================================

/-- Theorem 6 (Revealed-Preference Monotonicity of Optimal Model Size N*):
    If `(N1, D1)` minimizes lifecycle compute at serving demand `D_inf1` and
    `(N2, D2)` minimizes lifecycle compute at strictly larger demand `D_inf2 > D_inf1`,
    then necessarily `N2 <= N1` (higher serving demand never favors a larger model). -/
theorem optimal_N_monotone_nonincreasing_in_Dinf
    (N1 D1 N2 D2 D_inf1 D_inf2 : Nat)
    (hDemand : D_inf1 < D_inf2)
    (hOpt1   : lifecycleCompute N1 D1 D_inf1 <= lifecycleCompute N2 D2 D_inf1)
    (hOpt2   : lifecycleCompute N2 D2 D_inf2 <= lifecycleCompute N1 D1 D_inf2) :
    N2 <= N1 := by
  unfold lifecycleCompute at hOpt1 hOpt2
  -- Prove by contradiction: if N1 < N2, then (N2 - N1) * (D_inf2 - D_inf1) > 0,
  -- contradicting the sum of the two optimality inequalities.
  if hLe : N2 <= N1 then
    exact hLe
  else
    exfalso
    let dN := N2 - N1
    let dD := D_inf2 - D_inf1
    have hDiffN : 0 < dN := by omega
    have hDiffD : 0 < dD := by omega
    have hProdPos : 0 < dN * dD := Nat.mul_pos hDiffN hDiffD
    have hSum : 2 * N2 * D_inf2 + 2 * N1 * D_inf1 <= 2 * N1 * D_inf2 + 2 * N2 * D_inf1 := by
      omega
    have hN2eq : N2 = N1 + dN := by omega
    have hD2eq : D_inf2 = D_inf1 + dD := by omega
    have hLHS : 2 * N2 * D_inf2 + 2 * N1 * D_inf1 =
        2 * N1 * D_inf2 + 2 * N2 * D_inf1 + 2 * (dN * dD) := by
      rw [hN2eq, hD2eq]
      simp only [Nat.mul_add, Nat.add_mul, Nat.mul_assoc]
      omega
    omega

/-- Theorem 7 (Strict Reduction in Optimal N* Under Higher Serving Demand):
    Under the hypotheses of Theorem 6, whenever the optimal model changes (`N2 != N1`)
    as serving demand rises (`D_inf1 < D_inf2`), optimal model size strictly shrinks:
      `N2 < N1`. -/
theorem strict_optimal_N_reduction_under_higher_demand
    (N1 D1 N2 D2 D_inf1 D_inf2 : Nat)
    (hDemand : D_inf1 < D_inf2)
    (hOpt1   : lifecycleCompute N1 D1 D_inf1 <= lifecycleCompute N2 D2 D_inf1)
    (hOpt2   : lifecycleCompute N2 D2 D_inf2 <= lifecycleCompute N1 D1 D_inf2)
    (hNe     : N2 ≠ N1) :
    N2 < N1 := by
  have hLe := optimal_N_monotone_nonincreasing_in_Dinf N1 D1 N2 D2 D_inf1 D_inf2 hDemand hOpt1 hOpt2
  omega

-- ============================================================================
-- Theorems 8–10: Overtraining Ratio Growth & Inference Amortization
-- ============================================================================

/-- Theorem 8 (Smaller Iso-Loss Model Strictly Increases Overtraining Ratio D/N):
    When moving along an iso-loss contour to a smaller model `0 < N2 < N1` requires
    strictly more training tokens `0 < D1 < D2`, the overtraining ratio `D/N` strictly
    increases (`D1 / N1 < D2 / N2`), proved in cleared-denominator form: `D1 * N2 < D2 * N1`. -/
theorem iso_loss_smaller_N_implies_larger_overtrain_ratio
    (N1 D1 N2 D2 : Nat)
    (hN2pos : 0 < N2)
    (hD1pos : 0 < D1)
    (hN : N2 < N1)
    (hD : D1 < D2) :
    D1 * N2 < D2 * N1 := by
  have h1 : D1 * N2 < D1 * N1 := Nat.mul_lt_mul_of_pos_left hN hD1pos
  have h2 : D1 * N1 < D2 * N1 := Nat.mul_lt_mul_of_pos_right hD (by omega)
  exact Nat.lt_trans h1 h2

/-- Theorem 9 (Inference Compute Advantage Grows Strictly With Serving Demand):
    For `N2 < N1`, the inference savings `2 * (N1 - N2) * D_inf` strictly increase
    as serving volume grows from `D_inf1` to `D_inf2 > D_inf1`. -/
theorem lifecycle_compute_gap_strictly_grows_with_demand
    (N1 N2 D_inf1 D_inf2 : Nat)
    (hN : N2 < N1)
    (hD : D_inf1 < D_inf2) :
    2 * (N1 - N2) * D_inf1 < 2 * (N1 - N2) * D_inf2 := by
  have hPos : 0 < 2 * (N1 - N2) := by omega
  exact Nat.mul_lt_mul_of_pos_left hD hPos

/-- Theorem 10 (Training Compute Amortization Bound):
    Training compute `6 * N * D` is amortized to at most `1/m` of inference compute
    `2 * N * D_inf` (`m * (6 * N * D) <= 2 * N * D_inf`) whenever `3 * m * D <= D_inf`. -/
theorem training_amortization_within_1_over_m
    (N D D_inf m : Nat)
    (hVol : 3 * m * D <= D_inf) :
    m * (6 * N * D) <= 2 * N * D_inf := by
  have h1 : m * (6 * N * D) = 2 * N * (3 * m * D) := by
    have ha : 6 * N * D = (2 * N) * (3 * D) := by
      calc 6 * N * D
          = (2 * 3) * (N * D) := by rw [Nat.mul_assoc]
        _ = 2 * (3 * (N * D)) := Nat.mul_assoc 2 3 (N * D)
        _ = 2 * (3 * (D * N)) := by rw [Nat.mul_comm N D]
        _ = 2 * ((3 * D) * N) := by rw [Nat.mul_assoc 3 D N]
        _ = 2 * (N * (3 * D)) := by rw [Nat.mul_comm (3 * D) N]
        _ = (2 * N) * (3 * D) := (Nat.mul_assoc 2 N (3 * D)).symm
    rw [ha, Nat.mul_comm m (2 * N * (3 * D)), Nat.mul_assoc (2 * N) (3 * D) m]
    congr 1
    rw [Nat.mul_comm (3 * D) m, ← Nat.mul_assoc m 3 D, Nat.mul_comm m 3]
  rw [h1]
  exact Nat.mul_le_mul_left (2 * N) hVol

end InfAwareChinchilla
