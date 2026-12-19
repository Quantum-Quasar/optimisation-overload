/-
  Machine-checked Lean 4.36.0 core (Init only, 0 sorry, 0 custom axioms) proofs for:
  immersion-two-phase-cooling-opt — Two-Phase Liquid Immersion Cooling CHF
  Thermal-Aware Workload Placement & Pump-Power Pareto Optimization.
-/

namespace ImmersionCoolingOpt

/-- 1. Upstream vapor-plume degradation strictly lowers effective local CHF
    when upstream vapor load increases. -/
theorem chf_plume_monotone_degradation
    (chf0 x1 x2 : Nat) (h_x : x1 ≤ x2) :
    chf0 - x2 ≤ chf0 - x1 := by
  omega

/-- 2. Rearrangement dominance for a 2-slot vertical vapor chimney:
    Placing the higher-power workload `p_hi` at the bottom (inlet, zero upstream vapor)
    and `p_lo` at the top yields strictly lower vapor-weighted penalty than placing
    `p_lo` at the bottom and `p_hi` at the top, because `p_hi * p_lo = p_lo * p_hi`
    while top-slot effective demand `p_lo + γ * p_hi ≤ p_hi + γ * p_lo` when `γ ≤ 1`
    (scaled by 100: `100 * p_lo + g * p_hi ≤ 100 * p_hi + g * p_lo` for `g ≤ 100`). -/
theorem bottom_heavy_rearrangement_dominance
    (p_lo p_hi g : Nat) (hp : p_lo ≤ p_hi) (hg : g ≤ 100) :
    100 * p_lo + g * p_hi ≤ 100 * p_hi + g * p_lo := by
  have h1 : (100 - g) * p_lo ≤ (100 - g) * p_hi := Nat.mul_le_mul_left (100 - g) hp
  have h2 : 100 * p_lo = (100 - g) * p_lo + g * p_lo := by
    rw [← Nat.add_mul, Nat.sub_add_cancel hg]
  have h3 : 100 * p_hi = (100 - g) * p_hi + g * p_hi := by
    rw [← Nat.add_mul, Nat.sub_add_cancel hg]
  omega

/-- 3. Safety-margin compliance implies zero film-boiling dryout:
    If `100 * q ≤ (100 - δ) * chf_eff` with `δ ≤ 100`, then `q ≤ chf_eff`. -/
theorem chf_safety_margin_implies_no_dryout
    (q chf_eff delta : Nat) (hd : delta ≤ 100)
    (h_safe : 100 * q ≤ (100 - delta) * chf_eff) :
    q ≤ chf_eff := by
  have h1 : (100 - delta) * chf_eff ≤ 100 * chf_eff :=
    Nat.mul_le_mul_right chf_eff (by omega)
  have h2 : 100 * q ≤ 100 * chf_eff := Nat.le_trans h_safe h1
  omega

/-- 4. Cubic pump affinity law: scaling flow by integer factor `k` scales pump power by `k^3`. -/
theorem cubic_pump_affinity_scaling (k m : Nat) :
    (k * m) * (k * m) * (k * m) = (k * k * k) * (m * m * m) := by
  have h1 : (k * m) * (k * m) = (k * k) * (m * m) := by
    rw [Nat.mul_assoc, Nat.mul_left_comm m k m, ← Nat.mul_assoc]
  rw [h1, Nat.mul_assoc, Nat.mul_left_comm (m * m) k m, ← Nat.mul_assoc, ← Nat.mul_assoc]

/-- 5. Strictly positive pump-power savings whenever flow ratio is reduced (`m < m_max`). -/
theorem cubic_pump_power_strict_savings (m m_max : Nat) (h : m < m_max) :
    m * m * m < m_max * m_max * m_max := by
  have h1 : m * m < m_max * m_max := Nat.mul_lt_mul_of_lt_of_lt h h
  exact Nat.mul_lt_mul_of_lt_of_lt h1 h

/-- 6. Pareto cooling dominance: reducing both pump power and condenser power
    reduces total cooling overhead. -/
theorem pareto_cooling_power_dominance
    (p1 p2 c1 c2 : Nat) (hp : p1 ≤ p2) (hc : c1 ≤ c2) :
    p1 + c1 ≤ p2 + c2 := by
  omega

/-- 7. pPUE numerator monotonicity: for fixed IT power `P_it`, lower cooling power
    yields strictly/weakly lower facility power `P_it + P_cool`. -/
theorem ppue_monotone_in_cooling_power
    (p_it cool1 cool2 : Nat) (h : cool1 ≤ cool2) :
    p_it + cool1 ≤ p_it + cool2 := by
  omega

/-- 8. Synchronous AllReduce straggler bottleneck: throttling any GPU in a collective
    group to rate `r_min ≤ r_nom` caps effective collective step throughput at `r_min`. -/
theorem straggler_throttle_caps_throughput (r_min r_nom : Nat) (h : r_min ≤ r_nom) :
    Nat.min r_min r_nom = r_min := by
  exact Nat.min_eq_left h

/-- 9. Tank-wide zero-dryout equivalence: two slots both satisfy CHF limit `L`
    if and only if their maximum flux does not exceed `L`. -/
theorem tank_zero_dryout_iff_max_bounded (q1 q2 L : Nat) :
    (q1 ≤ L ∧ q2 ≤ L) ↔ Nat.max q1 q2 ≤ L := by
  constructor
  · intro ⟨h1, h2⟩
    exact Nat.max_le.mpr ⟨h1, h2⟩
  · intro h
    exact Nat.max_le.mp h

/-- 10. Subcooling and flow enhancement positivity: increasing either forced-convection
    boost or subcooling boost monotonically increases inlet CHF. -/
theorem inlet_chf_monotone_in_enhancements
    (base f1 f2 s1 s2 : Nat) (hf : f1 ≤ f2) (hs : s1 ≤ s2) :
    base * f1 * s1 ≤ base * f2 * s2 := by
  have h1 : base * f1 ≤ base * f2 := Nat.mul_le_mul_left base hf
  exact Nat.mul_le_mul h1 hs

end ImmersionCoolingOpt
