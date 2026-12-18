/-
  Formal Machine-Checked Proofs for Online Curriculum Bandits under
  Non-Stationary Learning Dynamics (`synthetic-data-curriculum-bandits/proofs.lean`)
  Lean 4.36.0 pure core (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms).

  Theorems proved:
    1. `reducible_progress_noise_invariant`:
       1-step loss decrease `(E + R_prev) - (E + R_curr) = R_prev - R_curr` is
       identically invariant to arbitrary additive irreducible entropy `E`.
    2. `reducible_progress_window_invariant`:
       Multi-step cumulative loss progress over any window `[0, n)` telescopes
       to `R 0 - R n`, independent of `E`.
    3. `noise_trap_raw_loss_dominance`:
       When `E_noise > E_learn + R_learn` and `R_noise = 0`, raw-loss selection
       strictly prefers the unlearnable noise arm, whereas reducible-progress
       selection strictly prefers the learnable arm whenever `dR_learn > 0`.
    4. `floored_simplex_sum_conservation`:
       For non-negative weights `q_0..q_{K-1}` summing to `S` and floor `f`
       with `K * f <= S`, the affine-floored mixture `p_k = f * S + (S - K * f) * q_k`
       conserves total probability mass: `sum_k p_k = S * S`.
    5. `floored_simplex_lower_bound`:
       Every arm in the floored simplex satisfies `p_k >= f * S`, guaranteeing
       `p_k >= p_crit * S` whenever `f >= p_crit`.
    6. `adaptive_floor_budget_savings`:
       Applying floor `p_min` only to `M < K` mastered domains and `p_probe < p_min`
       to `K - M` unlearned/noise domains saves exact compute budget
       `(K - M) * (p_min - p_probe) > 0` over the uniform floor `K * p_min`.
    7. `forgetting_zero_above_floor` & `forgetting_positive_at_zero`:
       Piecewise forgetting drift is identically `0` whenever `p >= p_crit`, and
       strictly positive (`> 0`) at `p = 0` for any mastered domain (`R0 > R`).
    8. `discounted_geom_sum_identity` & `discounted_effective_window_bound`:
       Exact telescoping identity `(b - a) * geomSum a b n + a^n = b^n` for `a <= b`,
       proving `(b - a) * geomSum a b n < b^n` whenever `0 < a < b` and `n >= 1`
       (effective discounted memory strictly bounded by `1 / (1 - gamma)`).
    9. `stationary_inertia_switch_lag`:
       Under zero discount (`gamma = 1`), if an early domain accumulated score
       `C_early` before saturating and a newly unlocked late domain earns
       `r_late > 0` per step, then for all `t` with `t * r_late <= C_early`,
       the stationary late score cannot overtake the saturated early domain.
   10. `dynamic_curriculum_dominates_static_two_phase`:
       In a 2-phase curriculum with orthogonal rewards `(r, 0)` and `(0, r)` over
       `T` steps per phase, every fixed static mixture `(w, S - w)` earns total
       scaled reward `T * S * r`, whereas phase-tracking dynamic curriculum earns
       `2 * T * S * r` (exact 2x strict dominance for `T, S, r > 0`).
   11. `real_anchor_variance_floor_invariant`:
       Under synthetic variance contraction `rho = a / b` and real-data anchor
       `alpha = c / d`, if `V_t` satisfies the scaled fixed-point lower bound,
       then `V_{t+1}` preserves the exact same lower bound (non-collapsing floor).
-/

namespace CurriculumBandits

/-! ### Helper: Finite sums over `0 .. n-1` -/

def sumN : Nat → (Nat → Int) → Int
  | 0, _     => 0
  | n + 1, f => sumN n f + f n

theorem sumN_const (n : Nat) (c : Int) : sumN n (fun _ => c) = (n : Int) * c := by
  induction n with
  | zero => simp [sumN]
  | succ k ih =>
    simp only [sumN, ih]
    have h : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [h, Int.add_mul, Int.one_mul]

theorem sumN_add (n : Nat) (f g : Nat → Int) :
    sumN n (fun j => f j + g j) = sumN n f + sumN n g := by
  induction n with
  | zero => simp [sumN]
  | succ k ih =>
    simp only [sumN, ih]
    omega

theorem sumN_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumN n (fun j => c * f j) = c * sumN n f := by
  induction n with
  | zero => simp [sumN]
  | succ k ih =>
    simp only [sumN, ih, Int.mul_add]

/-! ### Theorem 1 & 2: Additive-Noise Invariance of Reducible Learning Progress -/

/-- Theorem 1: 1-step learning progress is identically invariant to additive irreducible entropy `E`. -/
theorem reducible_progress_noise_invariant (E R_prev R_curr : Int) :
    (E + R_prev) - (E + R_curr) = R_prev - R_curr := by
  omega

/-- Theorem 2: Multi-step cumulative progress over `0 .. n-1` telescopes to `R 0 - R n`, invariant to `E`. -/
theorem reducible_progress_window_invariant (E : Int) (R : Nat → Int) (n : Nat) :
    sumN n (fun t => (E + R t) - (E + R (t + 1))) = R 0 - R n := by
  induction n with
  | zero =>
    simp [sumN]
  | succ k ih =>
    simp only [sumN, ih]
    omega

/-! ### Theorem 3: Raw-Loss Noise Trap vs. Reducible-Progress Dominance -/

/-- Theorem 3: Under high irreducible noise `E_noise > E_learn + R_learn` (with `R_noise = 0`),
    raw-loss selection strictly prefers the unlearnable noise domain while reducible-progress
    selection strictly prefers the learnable domain whenever `dR_learn > 0`. -/
theorem noise_trap_raw_loss_dominance
    (E_noise E_learn R_learn dR_learn : Int)
    (h_noise_high : E_noise > E_learn + R_learn)
    (h_learnable : dR_learn > 0) :
    (E_noise + 0 > E_learn + R_learn) ∧
    ((E_learn + R_learn) - (E_learn + (R_learn - dR_learn)) >
     (E_noise + 0) - (E_noise + 0)) := by
  omega

/-! ### Theorem 4 & 5: Simplex Conservation & Anti-Forgetting Lower Bound -/

/-- Theorem 4: Affine-floored distribution `p_k = f * S + (S - K * f) * q_k`
    conserves exact probability mass `sum_k p_k = S * S` whenever `sum_k q_k = S`. -/
theorem floored_simplex_sum_conservation
    (K : Nat) (f S : Int) (q : Nat → Int)
    (h_sum_q : sumN K q = S) :
    sumN K (fun k => f * S + (S - (K : Int) * f) * q k) = S * S := by
  rw [sumN_add, sumN_const, sumN_mul_left, h_sum_q]
  have h_sub : (S - (K : Int) * f) * S = S * S - (K : Int) * f * S := Int.sub_mul S ((K : Int) * f) S
  rw [h_sub]
  have h_assoc : (K : Int) * (f * S) = (K : Int) * f * S := (Int.mul_assoc (K : Int) f S).symm
  rw [h_assoc]
  omega

/-- Theorem 5: Every arm `k` in the floored simplex satisfies `p_k >= f * S`,
    guaranteeing the anti-forgetting floor whenever `K * f <= S` and `q k >= 0`. -/
theorem floored_simplex_lower_bound
    (K : Nat) (f S q_k : Int)
    (h_feas : (K : Int) * f ≤ S)
    (h_q_nonneg : 0 ≤ q_k) :
    f * S ≤ f * S + (S - (K : Int) * f) * q_k := by
  have h_rem : 0 ≤ S - (K : Int) * f := by omega
  have h_prod : 0 ≤ (S - (K : Int) * f) * q_k := Int.mul_nonneg h_rem h_q_nonneg
  omega

/-! ### Theorem 6: Adaptive Progress-Gated Floor Budget Savings -/

/-- Theorem 6: Applying `p_min` only to `M < K` mastered domains and `p_probe < p_min`
    to `K - M` unlearned/noise domains strictly reduces floor overhead by
    `(K - M) * (p_min - p_probe) > 0` compared to uniform floor `K * p_min`. -/
theorem adaptive_floor_budget_savings
    (K M p_min p_probe : Int)
    (h_MK : M < K)
    (h_probe : p_probe < p_min) :
    let uniform_budget := K * p_min
    let adaptive_budget := M * p_min + (K - M) * p_probe
    uniform_budget - adaptive_budget = (K - M) * (p_min - p_probe) ∧
    adaptive_budget < uniform_budget := by
  dsimp only
  have h_eq : K * p_min - (M * p_min + (K - M) * p_probe) = (K - M) * (p_min - p_probe) := by
    have h1 : (K - M) * p_min = K * p_min - M * p_min := Int.sub_mul K M p_min
    have h2 : (K - M) * (p_min - p_probe) = (K - M) * p_min - (K - M) * p_probe :=
      Int.mul_sub (K - M) p_min p_probe
    omega
  have h_pos1 : 0 < K - M := by omega
  have h_pos2 : 0 < p_min - p_probe := by omega
  have h_prod : 0 < (K - M) * (p_min - p_probe) := Int.mul_pos h_pos1 h_pos2
  constructor
  · exact h_eq
  · omega

/-! ### Theorem 7: Piecewise Catastrophic Forgetting Drift -/

/-- Scaled quadratic forgetting drift: `0` if `p >= p_crit`, else `lam * (p_crit - p)^2 * (R0 - R)`. -/
def forgettingDrift (lam p p_crit R0 R : Int) : Int :=
  if p ≥ p_crit then 0
  else lam * (p_crit - p) * (p_crit - p) * (R0 - R)

/-- Theorem 7a: Maintaining `p >= p_crit` guarantees identically zero forgetting drift. -/
theorem forgetting_zero_above_floor (lam p p_crit R0 R : Int) (h_floor : p ≥ p_crit) :
    forgettingDrift lam p p_crit R0 R = 0 := by
  simp [forgettingDrift, h_floor]

/-- Theorem 7b: Dropping a mastered domain (`R0 > R`) to `p = 0 < p_crit` induces strictly positive forgetting. -/
theorem forgetting_positive_at_zero
    (lam p_crit R0 R : Int)
    (h_lam : 0 < lam)
    (h_crit : 0 < p_crit)
    (h_mastered : R < R0) :
    0 < forgettingDrift lam 0 p_crit R0 R := by
  have h_not : ¬ ((0 : Int) ≥ p_crit) := by omega
  simp only [forgettingDrift, h_not, ↓reduceIte, Int.sub_zero]
  have h1 : 0 < lam * p_crit := Int.mul_pos h_lam h_crit
  have h2 : 0 < lam * p_crit * p_crit := Int.mul_pos h1 h_crit
  have h3 : 0 < R0 - R := by omega
  exact Int.mul_pos h2 h3

/-! ### Theorem 8: Exact Discounted Effective Memory Horizon Bound -/

/-- Scaled finite geometric sum `geomSum a b n = sum_{j=0}^{n-1} a^j * b^{n-1-j}`.
    Dividing by `b^{n-1}` yields `sum_{j=0}^{n-1} (a/b)^j`. -/
def geomSum (a b : Nat) : Nat → Nat
  | 0     => 0
  | n + 1 => b * geomSum a b n + a ^ n

/-- Theorem 8a: Exact telescoping identity `(b - a) * geomSum a b n + a^n = b^n` for `a <= b`. -/
theorem discounted_geom_sum_identity (a b n : Nat) (h_ab : a ≤ b) :
    (b - a) * geomSum a b n + a ^ n = b ^ n := by
  induction n with
  | zero =>
    simp [geomSum]
  | succ k ih =>
    simp only [geomSum]
    have h_dist : (b - a) * (b * geomSum a b k + a ^ k) =
                  b * ((b - a) * geomSum a b k) + (b - a) * a ^ k := by
      rw [Nat.mul_add]
      have h_swap : (b - a) * (b * geomSum a b k) = b * ((b - a) * geomSum a b k) := by
        rw [← Nat.mul_assoc, Nat.mul_comm (b - a) b, Nat.mul_assoc]
      rw [h_swap]
    rw [h_dist]
    have h_step : (b - a) * a ^ k + a ^ (k + 1) = b * a ^ k := by
      rw [Nat.pow_succ, Nat.mul_comm (a ^ k) a, ← Nat.add_mul]
      have h_ba : b - a + a = b := Nat.sub_add_cancel h_ab
      rw [h_ba]
    have h_rearr : b * ((b - a) * geomSum a b k) + (b - a) * a ^ k + a ^ (k + 1) =
                   b * ((b - a) * geomSum a b k) + ((b - a) * a ^ k + a ^ (k + 1)) := by
      omega
    rw [h_rearr, h_step, ← Nat.mul_add, ih, Nat.pow_succ, Nat.mul_comm]

/-- Theorem 8b: For `0 < a < b` (`gamma = a/b in (0,1)`), effective discounted memory
    is strictly bounded by `1 / (1 - gamma)` for every horizon `n`:
    `(b - a) * geomSum a b n < b^n`. -/
theorem discounted_effective_window_bound (a b n : Nat) (h_a : 0 < a) (h_ab : a < b) :
    (b - a) * geomSum a b n < b ^ n := by
  have h_id := discounted_geom_sum_identity a b n (Nat.le_of_lt h_ab)
  have h_pow_pos : 0 < a ^ n := Nat.pow_pos h_a
  omega

/-! ### Theorem 9: Stationary EXP3 Phase-Transition Inertia Lag -/

/-- Theorem 9: With zero discount (`gamma = 1`), if an early domain accumulated score
    `C_early` before saturating (0 progress thereafter) and a newly unlocked late domain
    earns `r_late > 0` per step, then for every post-shift step `t` with
    `t * r_late <= C_early`, the stationary late score cannot overtake the early domain. -/
theorem stationary_inertia_switch_lag
    (C_early r_late t : Int)
    (h_lag : t * r_late ≤ C_early) :
    sumN t.toNat (fun _ => r_late) ≤ C_early ∨ t < 0 := by
  by_cases ht : t < 0
  · exact Or.inr ht
  · left
    rw [sumN_const]
    have h_toNat : ((t.toNat : Nat) : Int) = t := by omega
    rw [h_toNat]
    exact h_lag

/-! ### Theorem 10: Strict Dominance of Dynamic Curriculum over Every Static Mixture -/

/-- Theorem 10: In a 2-phase curriculum (`T` steps per phase) where Phase 1 has active
    reward `(r, 0)` and Phase 2 has active reward `(0, r)`, ANY fixed static mixture
    `(w, S - w)` earns total scaled reward `T * S * r`, whereas a phase-tracking
    dynamic curriculum earns `2 * T * S * r` (exact 2x dominance). -/
theorem dynamic_curriculum_dominates_static_two_phase
    (T S w r : Int)
    (hT : 0 < T) (hS : 0 < S) (hr : 0 < r) :
    let static_reward := T * (w * r) + T * ((S - w) * r)
    let dynamic_reward := T * (S * r) + T * (S * r)
    static_reward = T * S * r ∧
    dynamic_reward = 2 * static_reward ∧
    static_reward < dynamic_reward := by
  dsimp only
  have h_stat : T * (w * r) + T * ((S - w) * r) = T * S * r := by
    rw [← Int.mul_add, ← Int.add_mul]
    have h_w : w + (S - w) = S := by omega
    rw [h_w, Int.mul_assoc]
  have h_dyn : T * (S * r) + T * (S * r) = 2 * (T * S * r) := by
    have h_a : T * (S * r) = T * S * r := (Int.mul_assoc T S r).symm
    rw [h_a]
    omega
  have h_pos1 : 0 < T * S := Int.mul_pos hT hS
  have h_pos2 : 0 < T * S * r := Int.mul_pos h_pos1 hr
  refine ⟨h_stat, ?_, ?_⟩
  · rw [h_stat, h_dyn]
  · rw [h_stat, h_dyn]; omega

/-! ### Theorem 11: Real-Data Anchor Non-Collapsing Variance Floor Invariant -/

/-- Theorem 11: Under synthetic contraction `rho = a/b` and real-data anchor `alpha = c/d`
    (with `0 < a < b`, `0 < c < d`), let `D = b * d - (d - c) * a > 0`.
    If current variance `V_t` satisfies the scaled fixed-point lower bound
    `D * V_t >= b * c * V_0`, then the next-generation variance
    `b * d * V_{t+1} = b * c * V_0 + (d - c) * a * V_t` preserves the exact
    same floor: `D * (b * d * V_{t+1}) >= b * d * (b * c * V_0)`. -/
theorem real_anchor_variance_floor_invariant
    (a b c d V0 Vt : Int)
    (ha : 0 ≤ a) (hcd : c ≤ d)
    (h_floor : (b * d - (d - c) * a) * Vt ≥ b * c * V0) :
    (b * d - (d - c) * a) * (b * c * V0 + (d - c) * a * Vt) ≥
    (b * d) * (b * c * V0) := by
  let D := b * d - (d - c) * a
  let K := (d - c) * a
  have hK : 0 ≤ K := Int.mul_nonneg (by omega) ha
  have h_step : D * (b * c * V0 + K * Vt) = D * (b * c * V0) + K * (D * Vt) := by
    rw [Int.mul_add]
    have h_swap : D * (K * Vt) = K * (D * Vt) := by
      rw [← Int.mul_assoc, Int.mul_comm D K, Int.mul_assoc]
    rw [h_swap]
  have h_mono : K * (b * c * V0) ≤ K * (D * Vt) := Int.mul_le_mul_of_nonneg_left h_floor hK
  have h_comb : D * (b * c * V0) + K * (b * c * V0) = (b * d) * (b * c * V0) := by
    rw [← Int.add_mul]
    have h_DK : D + K = b * d := by omega
    rw [h_DK]
  change D * (b * c * V0 + K * Vt) ≥ (b * d) * (b * c * V0)
  rw [h_step, ← h_comb]
  omega

end CurriculumBandits
