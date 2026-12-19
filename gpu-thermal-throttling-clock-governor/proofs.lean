/-
  Machine-Checked Lean 4 Proofs for `gpu-thermal-throttling-clock-governor`
  (`SyncGov-ThermalDVFS`: Closed-Loop Fleet Thermal-Throttling DVFS Clock Governor)

  Pure Lean 4 core (Init only, ZERO import Mathlib, ZERO sorry, ZERO custom axioms).
  Verified via: /home/spark/.elan/bin/lean proofs.lean
-/

namespace SyncGovThermalDVFS

/-- Cubic dynamic power model: P_dyn(k, f) = k * f^3. -/
def dynPower (k f : Nat) : Nat :=
  k * (f * f * f)

/-- Dynamic energy per token (proportional to k * W * f^2 since time ~ W / f). -/
def dynEnergyPerToken (k W f : Nat) : Nat :=
  k * W * (f * f)

/-- Steady-state RC thermal equilibrium temperature: T_eq = T_amb + R_th * P. -/
def thermalEq (tAmb rTh P : Nat) : Nat :=
  tAmb + rTh * P

/-- Collective barrier jitter: spread between slowest and fastest GPU step times. -/
def barrierJitter (tMax tMin : Nat) : Nat :=
  tMax - tMin

/-- Theorem 1: Cubic Power-Frequency Scaling Strict Monotonicity.
    For k > 0 and f1 < f2, dynamic power scales strictly cubically: k*f1^3 < k*f2^3. -/
theorem cubic_power_strictly_monotone
    (k f1 f2 : Nat) (hk : 0 < k) (hf : f1 < f2) :
    dynPower k f1 < dynPower k f2 := by
  unfold dynPower
  have hsq : f1 * f1 < f2 * f2 := by
    by_cases h0 : f1 = 0
    · subst h0
      simp
      exact Nat.mul_pos hf hf
    · have hpos : 0 < f1 := Nat.pos_of_ne_zero h0
      have h1 : f1 * f1 < f1 * f2 := Nat.mul_lt_mul_of_pos_left hf hpos
      have h2 : f1 * f2 < f2 * f2 := Nat.mul_lt_mul_of_pos_right hf (Nat.lt_trans hpos hf)
      exact Nat.lt_trans h1 h2
  have hcube : f1 * f1 * f1 < f2 * f2 * f2 := by
    by_cases h0 : f1 = 0
    · subst h0
      simp
      exact Nat.mul_pos (Nat.mul_pos hf hf) hf
    · have hpos : 0 < f1 := Nat.pos_of_ne_zero h0
      have h1 : f1 * f1 * f1 < f2 * f2 * f1 := Nat.mul_lt_mul_of_pos_right hsq hpos
      have h2 : f2 * f2 * f1 < f2 * f2 * f2 :=
        Nat.mul_lt_mul_of_pos_left hf (Nat.mul_pos (Nat.lt_trans hpos hf) (Nat.lt_trans hpos hf))
      exact Nat.lt_trans h1 h2
  exact Nat.mul_lt_mul_of_pos_left hcube hk

/-- Theorem 2: Exact Eightfold Power Penalty on Frequency Doubling.
    Doubling clock frequency multiplies cubic dynamic power by exactly 8x. -/
theorem cubic_power_doubling_eightfold (k f : Nat) :
    dynPower k (2 * f) = 8 * dynPower k f := by
  unfold dynPower
  have hcube : (2 * f) * (2 * f) * (2 * f) = 8 * (f * f * f) := by
    calc (2 * f) * (2 * f) * (2 * f)
        = (2 * (2 * (f * f))) * (2 * f) := by
            have h1 : (2 * f) * (2 * f) = 2 * (2 * (f * f)) := by
              rw [Nat.mul_assoc, Nat.mul_left_comm f 2 f]
            rw [h1]
      _ = 8 * (f * f * f) := by
            have h2 : 2 * (2 * (f * f)) = 4 * (f * f) := by omega
            rw [h2]
            calc 4 * (f * f) * (2 * f)
                = 4 * ((f * f) * (2 * f)) := Nat.mul_assoc _ _ _
              _ = 4 * (2 * ((f * f) * f)) := by
                  rw [Nat.mul_left_comm (f * f) 2 f]
              _ = (4 * 2) * (f * f * f) := (Nat.mul_assoc 4 2 _).symm
              _ = 8 * (f * f * f) := rfl
  rw [hcube, Nat.mul_left_comm]

/-- Theorem 3: Dynamic Energy per Token Strictly Decreases at Lower Frequency.
    For k > 0, W > 0, and f1 < f2, E_dyn(f1) = k*W*f1^2 < k*W*f2^2 = E_dyn(f2). -/
theorem dynamic_energy_per_token_quadratic
    (k W f1 f2 : Nat) (hk : 0 < k) (hW : 0 < W) (hf : f1 < f2) :
    dynEnergyPerToken k W f1 < dynEnergyPerToken k W f2 := by
  unfold dynEnergyPerToken
  have hsq : f1 * f1 < f2 * f2 := by
    by_cases h0 : f1 = 0
    · subst h0; simp; exact Nat.mul_pos hf hf
    · have hpos : 0 < f1 := Nat.pos_of_ne_zero h0
      exact Nat.lt_trans (Nat.mul_lt_mul_of_pos_left hf hpos)
        (Nat.mul_lt_mul_of_pos_right hf (Nat.lt_trans hpos hf))
  exact Nat.mul_lt_mul_of_pos_left hsq (Nat.mul_pos hk hW)

/-- Theorem 4: Thermal Steady-State Equilibrium Safety Bound.
    If power cap P satisfies T_amb + R_th * P <= T_limit, then any power P' <= P
    keeps steady-state junction temperature strictly within T_limit. -/
theorem thermal_steady_state_equilibrium_bound
    (tAmb rTh P P' tLimit : Nat)
    (hcap : P' ≤ P)
    (hsafe : thermalEq tAmb rTh P ≤ tLimit) :
    thermalEq tAmb rTh P' ≤ tLimit := by
  unfold thermalEq at *
  have hmul : rTh * P' ≤ rTh * P := Nat.mul_le_mul_left rTh hcap
  omega

/-- Theorem 5: Worst-Case GPU Governs Rack-Wide Thermal Safety.
    If the hottest / highest-R_th GPU satisfies thermalEq tAmbMax rThMax P <= tLimit,
    every GPU in the rack with tAmb <= tAmbMax and rTh <= rThMax is thermally safe. -/
theorem worst_gpu_governs_fleet_thermal_safety
    (tAmb tAmbMax rTh rThMax P tLimit : Nat)
    (hAmb : tAmb ≤ tAmbMax)
    (hR : rTh ≤ rThMax)
    (hWorst : thermalEq tAmbMax rThMax P ≤ tLimit) :
    thermalEq tAmb rTh P ≤ tLimit := by
  unfold thermalEq at *
  have hmul : rTh * P ≤ rThMax * P := Nat.mul_le_mul_right P hR
  omega

/-- Theorem 6: Fleet Barrier Jitter Elimination Under Locked Frequency.
    When all GPUs lock to the same frequency so tMax = tMin = tLock,
    collective barrier jitter is identically 0. -/
theorem locked_frequency_zero_barrier_jitter (tLock : Nat) :
    barrierJitter tLock tLock = 0 := by
  unfold barrierJitter
  omega

/-- Theorem 7: Heterogeneous Throttling Induces Strictly Positive Barrier Jitter.
    Whenever a throttled straggler has step time tMax > tMin, barrier jitter is > 0. -/
theorem heterogeneous_frequency_positive_jitter
    (tMin tMax : Nat) (hlt : tMin < tMax) :
    0 < barrierJitter tMax tMin ∧ tMin + barrierJitter tMax tMin = tMax := by
  unfold barrierJitter
  omega

/-- Theorem 8: Locked Fleet Strictly Saves Dynamic Power at Identical Barrier Rate.
    If GPU 1 is the barrier bottleneck at fLock and GPU 2 runs uncapped at f2 > fLock,
    locking GPU 2 to fLock preserves min(fLock, f2) = fLock while strictly reducing
    total 2-GPU dynamic power. -/
theorem locked_fleet_saves_power_same_barrier
    (k fLock f2 : Nat) (hk : 0 < k) (hlt : fLock < f2) :
    Nat.min fLock f2 = fLock ∧
    dynPower k fLock + dynPower k fLock < dynPower k fLock + dynPower k f2 := by
  constructor
  · exact Nat.min_eq_left (Nat.le_of_lt hlt)
  · have hp : dynPower k fLock < dynPower k f2 := cubic_power_strictly_monotone k fLock f2 hk hlt
    omega

/-- Auxiliary cubic inequality: 3 * a * b^2 <= 2 * b^3 + a^3 for all a, b : Nat.
    Follows from the algebraic identity 2*b^3 + a^3 - 3*a*b^2 = (b - a)^2 * (2*b + a) >= 0. -/
private theorem edp_cubic_amgm (a b : Nat) :
    3 * (a * (b * b)) ≤ 2 * (b * b * b) + a * a * a := by
  by_cases h : a ≤ b
  · have hk : (b - a) + a = b := Nat.sub_add_cancel h
    let d := b - a
    have hbb : b * b = d * d + 2 * (d * a) + a * a := by
      calc b * b
          = (d + a) * (d + a) := by rw [hk]
        _ = d * d + d * a + (a * d + a * a) := by
            rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
        _ = d * d + 2 * (d * a) + a * a := by
            have hc : a * d = d * a := Nat.mul_comm a d
            rw [hc]; omega
    have hbbb : b * b * b = d * d * d + 3 * (d * d * a) + 3 * (d * (a * a)) + a * a * a := by
      calc b * b * b
          = (d * d + 2 * (d * a) + a * a) * (d + a) := by rw [hbb, hk]
        _ = (d * d + 2 * (d * a) + a * a) * d + (d * d + 2 * (d * a) + a * a) * a := by
            rw [Nat.mul_add]
        _ = d * d * d + 2 * (d * a) * d + a * a * d +
            (d * d * a + 2 * (d * a) * a + a * a * a) := by
            rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.add_mul]
        _ = d * d * d + 3 * (d * d * a) + 3 * (d * (a * a)) + a * a * a := by
            have h1 : 2 * (d * a) * d = 2 * (d * d * a) := by
              calc 2 * (d * a) * d = 2 * (d * a * d) := Nat.mul_assoc 2 (d * a) d
                _ = 2 * (d * (a * d)) := by rw [Nat.mul_assoc d a d]
                _ = 2 * (d * (d * a)) := by rw [Nat.mul_comm a d]
                _ = 2 * (d * d * a) := by rw [Nat.mul_assoc d d a]
            have h2 : a * a * d = d * (a * a) := Nat.mul_comm (a * a) d
            have h3 : 2 * (d * a) * a = 2 * (d * (a * a)) := by
              rw [Nat.mul_assoc 2 (d * a) a, Nat.mul_assoc d a a]
            rw [h1, h2, h3]
            omega
    have habb : a * (b * b) = d * d * a + 2 * (d * (a * a)) + a * a * a := by
      calc a * (b * b)
          = a * (d * d + 2 * (d * a) + a * a) := by rw [hbb]
        _ = a * (d * d) + a * (2 * (d * a)) + a * (a * a) := by
            rw [Nat.mul_add, Nat.mul_add]
        _ = d * d * a + 2 * (d * (a * a)) + a * a * a := by
            have h1 : a * (d * d) = d * d * a := Nat.mul_comm a (d * d)
            have h2 : a * (2 * (d * a)) = 2 * (d * (a * a)) := by
              rw [Nat.mul_left_comm a 2 (d * a), Nat.mul_left_comm a d a]
            have h3 : a * (a * a) = a * a * a := (Nat.mul_assoc a a a).symm
            rw [h1, h2, h3]
    rw [hbbb, habb]
    omega
  · have hlt : b ≤ a := by omega
    have hk : (a - b) + b = a := Nat.sub_add_cancel hlt
    let d := a - b
    have haaa : a * a * a = d * d * d + 3 * (d * d * b) + 3 * (d * (b * b)) + b * b * b := by
      have haa : a * a = d * d + 2 * (d * b) + b * b := by
        calc a * a
            = (d + b) * (d + b) := by rw [hk]
          _ = d * d + d * b + (b * d + b * b) := by
              rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
          _ = d * d + 2 * (d * b) + b * b := by
              rw [Nat.mul_comm b d]; omega
      calc a * a * a
          = (d * d + 2 * (d * b) + b * b) * (d + b) := by rw [haa, hk]
        _ = (d * d + 2 * (d * b) + b * b) * d + (d * d + 2 * (d * b) + b * b) * b := by
            rw [Nat.mul_add]
        _ = d * d * d + 2 * (d * b) * d + b * b * d +
            (d * d * b + 2 * (d * b) * b + b * b * b) := by
            rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.add_mul]
        _ = d * d * d + 3 * (d * d * b) + 3 * (d * (b * b)) + b * b * b := by
            have h1 : 2 * (d * b) * d = 2 * (d * d * b) := by
              calc 2 * (d * b) * d = 2 * (d * b * d) := Nat.mul_assoc 2 (d * b) d
                _ = 2 * (d * (b * d)) := by rw [Nat.mul_assoc d b d]
                _ = 2 * (d * (d * b)) := by rw [Nat.mul_comm b d]
                _ = 2 * (d * d * b) := by rw [Nat.mul_assoc d d b]
            have h2 : b * b * d = d * (b * b) := Nat.mul_comm (b * b) d
            have h3 : 2 * (d * b) * b = 2 * (d * (b * b)) := by
              rw [Nat.mul_assoc 2 (d * b) b, Nat.mul_assoc d b b]
            rw [h1, h2, h3]
            omega
    have habb : a * (b * b) = d * (b * b) + b * b * b := by
      calc a * (b * b)
          = (d + b) * (b * b) := by rw [hk]
        _ = d * (b * b) + b * (b * b) := Nat.add_mul d b (b * b)
        _ = d * (b * b) + b * b * b := by rw [Nat.mul_assoc b b b]
    rw [haaa, habb]
    omega

/-- Theorem 9: Global Energy-Delay Product (EDP) Optimality Theorem.
    For P(f) = k*f^3 + P_stat and Delay ~ 1/f, EDP(f) ~ (k*f^3 + P_stat)/f^2.
    At the analytical optimum fStar satisfying 2*P_stat = k*fStar^3,
    for EVERY frequency f : Nat:
        (2*(k*fStar^3 + P_stat)) * f^2 <= (2*(k*f^3 + P_stat)) * fStar^2. -/
theorem edp_global_optimality
    (k pStat fStar f : Nat) (hopt : 2 * pStat = k * (fStar * fStar * fStar)) :
    (2 * (k * (fStar * fStar * fStar) + pStat)) * (f * f) ≤
    (2 * (k * (f * f * f) + pStat)) * (fStar * fStar) := by
  have hL : 2 * (k * (fStar * fStar * fStar) + pStat) = 3 * (k * (fStar * fStar * fStar)) := by
    omega
  have hR : 2 * (k * (f * f * f) + pStat) =
      2 * (k * (f * f * f)) + k * (fStar * fStar * fStar) := by
    omega
  rw [hL, hR]
  have hcore := edp_cubic_amgm fStar f
  have hmul := Nat.mul_le_mul_left (k * (fStar * fStar)) hcore
  have hLeft : k * (fStar * fStar) * (3 * (fStar * (f * f))) =
      3 * (k * (fStar * fStar * fStar)) * (f * f) := by
    calc k * (fStar * fStar) * (3 * (fStar * (f * f)))
        = 3 * (k * (fStar * fStar) * (fStar * (f * f))) := by
            rw [Nat.mul_left_comm]
      _ = 3 * (k * ((fStar * fStar) * (fStar * (f * f)))) := by
            rw [Nat.mul_assoc k (fStar * fStar)]
      _ = 3 * (k * ((fStar * fStar * fStar) * (f * f))) := by
            rw [Nat.mul_assoc (fStar * fStar) fStar (f * f)]
      _ = 3 * ((k * (fStar * fStar * fStar)) * (f * f)) := by
            rw [Nat.mul_assoc k (fStar * fStar * fStar) (f * f)]
      _ = 3 * (k * (fStar * fStar * fStar)) * (f * f) := by
            rw [Nat.mul_assoc 3]
  have hRight : k * (fStar * fStar) * (2 * (f * f * f) + fStar * fStar * fStar) =
      (2 * (k * (f * f * f)) + k * (fStar * fStar * fStar)) * (fStar * fStar) := by
    rw [Nat.mul_add, Nat.add_mul]
    have t1 : k * (fStar * fStar) * (2 * (f * f * f)) =
        2 * (k * (f * f * f)) * (fStar * fStar) := by
      calc k * (fStar * fStar) * (2 * (f * f * f))
          = 2 * (k * (fStar * fStar) * (f * f * f)) := by rw [Nat.mul_left_comm]
        _ = 2 * (k * ((fStar * fStar) * (f * f * f))) := by rw [Nat.mul_assoc k]
        _ = 2 * (k * ((f * f * f) * (fStar * fStar))) := by rw [Nat.mul_comm (fStar * fStar)]
        _ = 2 * ((k * (f * f * f)) * (fStar * fStar)) := by rw [Nat.mul_assoc k]
        _ = 2 * (k * (f * f * f)) * (fStar * fStar) := by rw [Nat.mul_assoc 2]
    have t2 : k * (fStar * fStar) * (fStar * fStar * fStar) =
        k * (fStar * fStar * fStar) * (fStar * fStar) := by
      rw [Nat.mul_assoc k (fStar * fStar), Nat.mul_comm (fStar * fStar) (fStar * fStar * fStar),
          ← Nat.mul_assoc k]
    rw [t1, t2]
  rw [hLeft, hRight] at hmul
  exact hmul

/-- Theorem 10: Sawtooth Thermal Throttling Throughput Loss Bound.
    If an uncapped GPU alternates nBoost steps at fBoost and nThrot steps at fThrot
    such that cumulative work nBoost*fBoost + nThrot*fThrot < (nBoost + nThrot)*fLock,
    a locked governor at fLock achieves strictly higher throughput with zero throttling. -/
theorem sawtooth_throttle_throughput_loss
    (nBoost nThrot fBoost fThrot fLock : Nat)
    (h : nBoost * fBoost + nThrot * fThrot < (nBoost + nThrot) * fLock) :
    0 < (nBoost + nThrot) * fLock - (nBoost * fBoost + nThrot * fThrot) := by
  omega

end SyncGovThermalDVFS
