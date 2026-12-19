/-!
# Formal Proofs: Direct-to-Chip Liquid-Cooling CDU Flow & Supply-Temperature Co-Optimization
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace DatacenterCduCoolantFlowOpt

/-- Cubic pump affinity power: `k * m^3`. -/
def pumpPower (k m : Nat) : Nat :=
  k * (m * m * m)

/-- Total facility power: `pIT + pPump + pChiller + pAux`. -/
def totalFacilityPower (pIT pPump pChiller pAux : Nat) : Nat :=
  pIT + pPump + pChiller + pAux

/-- Junction temperature decomposition (scaled integers): `tSup + dTCoolHalf + dTCp`. -/
def junctionTemp (tSup dTCoolHalf dTCp : Nat) : Nat :=
  tSup + dTCoolHalf + dTCp

/-- Theorem 1: Doubling CDU flow rate increases pump power by exactly 8x (cubic affinity law). -/
theorem pump_affinity_double_flow_8x (k m : Nat) :
    pumpPower k (2 * m) = 8 * pumpPower k m := by
  unfold pumpPower
  have h : 2 * m * (2 * m) * (2 * m) = 8 * (m * m * m) := by
    calc 2 * m * (2 * m) * (2 * m)
        = (2 * 2 * 2) * (m * m * m) := by
          simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
      _ = 8 * (m * m * m) := by rfl
  rw [h, Nat.mul_left_comm]

/-- Theorem 2: Halving CDU flow saves 7/8 (87.5%) of pump power. -/
theorem pump_halving_saves_7_8ths (k m : Nat) :
    pumpPower k (2 * m) - pumpPower k m = 7 * pumpPower k m := by
  rw [pump_affinity_double_flow_8x]
  omega

/-- Theorem 3: Strictly lower CDU flow strictly lowers pump power when `k > 0`. -/
theorem pump_power_strictly_monotone (k m1 m2 : Nat) (hk : 0 < k) (hm : m1 < m2) :
    pumpPower k m1 < pumpPower k m2 := by
  unfold pumpPower
  have hsq : m1 * m1 < m2 * m2 := by
    have h1 : m1 * m1 ≤ m1 * m2 := Nat.mul_le_mul_left m1 (Nat.le_of_lt hm)
    have h2 : m1 * m2 < m2 * m2 := Nat.mul_lt_mul_of_pos_right hm (by omega)
    exact Nat.lt_of_le_of_lt h1 h2
  have hcu : m1 * m1 * m1 < m2 * m2 * m2 := by
    have h1 : m1 * m1 * m1 ≤ m1 * m1 * m2 := Nat.mul_le_mul_left (m1 * m1) (Nat.le_of_lt hm)
    have h2 : m1 * m1 * m2 < m2 * m2 * m2 := Nat.mul_lt_mul_of_pos_right hsq (by omega)
    exact Nat.lt_of_le_of_lt h1 h2
  exact Nat.mul_lt_mul_of_pos_left hcu hk

/-- Theorem 4: Lower combined pump + chiller power strictly reduces total facility power (and PUE). -/
theorem lower_cooling_lowers_total_power (pIT pPump1 pPump2 pChill1 pChill2 pAux : Nat)
    (h : pPump1 + pChill1 < pPump2 + pChill2) :
    totalFacilityPower pIT pPump1 pChill1 pAux < totalFacilityPower pIT pPump2 pChill2 pAux := by
  unfold totalFacilityPower
  omega

/-- Theorem 5: PUE numerator is always at least IT power (`PUE >= 1.0`). -/
theorem facility_power_ge_it_power (pIT pPump pChill pAux : Nat) :
    pIT ≤ totalFacilityPower pIT pPump pChill pAux := by
  unfold totalFacilityPower
  omega

/-- Theorem 6: Raising supply temperature while respecting junction limit `tMax` requires
    `tSup <= tMax - dTCoolHalf - dTCp`. -/
theorem max_feasible_supply_temp_bound (tSup dTCoolHalf dTCp tMax : Nat)
    (h : junctionTemp tSup dTCoolHalf dTCp ≤ tMax) :
    tSup ≤ tMax - dTCoolHalf - dTCp := by
  unfold junctionTemp at h
  omega

/-- Theorem 7: Tighter thermal margin strictly expands available supply-temperature headroom. -/
theorem smaller_margin_expands_tsup_headroom (tMax mSmall mLarge : Nat)
    (hlt : mSmall < mLarge) (hle : mLarge ≤ tMax) :
    tMax - mLarge < tMax - mSmall := by
  omega

/-- Theorem 8: Free-cooling threshold check — when `tSup >= tAmb + approach`, mechanical lift is 0. -/
theorem free_cooling_zero_mechanical_lift (tSup tAmb approach : Nat)
    (h : tAmb + approach ≤ tSup) :
    (tAmb + approach) - tSup = 0 := by
  omega

/-- Theorem 9: Reducing chiller power from 25% of IT to 5% of IT cuts cooling overhead by 5x. -/
theorem economizer_cuts_chiller_overhead_5x (pIT : Nat) :
    5 * (pIT * 5) = pIT * 25 := by
  omega

/-- Theorem 10: Total cooling energy over two steps is additive and monotone in each step's cooling. -/
theorem two_step_cooling_monotone (c1 a1 c2 a2 : Nat) (h1 : c1 ≤ a1) (h2 : c2 ≤ a2) :
    c1 + c2 ≤ a1 + a2 := by
  omega

end DatacenterCduCoolantFlowOpt
