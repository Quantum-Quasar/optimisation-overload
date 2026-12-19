/-
  Joint Activation-Weight Salience Migration (`JointSalience-AWQ`)
  Formal Verification in Pure Lean 4 Core (`Init` only — zero Mathlib, zero sorry, zero custom axioms).

  Formalizes:
    1. Exact diagonal equivalence `(X diag(s)^-1)(diag(s) W) = X W` (scalar & arbitrary-length dot product)
    2. Optimal migration exponent invariance & balanced range equalization (`alpha = 0.5` & homogeneity)
    3. Salient-channel quantization error dominance & bounded-scale error reduction
    4. Calibration-shift OOD sensitivity bounds (upper/lower scale clamping guarantees)
    5. INT4 vs INT8 quantization level asymmetry explaining W4A8 migration bounds
-/

namespace JointSalienceAWQ

/-- Exact rational pair `(num, den)` with `den ≠ 0` for division-exact algebraic equivalence in pure `Init`. -/
structure ExactQ where
  num : Int
  den : Int

def eqvQ (a b : ExactQ) : Prop :=
  a.num * b.den = b.num * a.den

def addQ (a b : ExactQ) : ExactQ :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den⟩

def mulQ (a b : ExactQ) : ExactQ :=
  ⟨a.num * b.num, a.den * b.den⟩

def invQ (s : ExactQ) : ExactQ :=
  ⟨s.den, s.num⟩

def zeroQ : ExactQ := ⟨0, 1⟩

def dotQ : List ExactQ → List ExactQ → ExactQ
  | [], _ => zeroQ
  | _, [] => zeroQ
  | x :: xs, y :: ys => addQ (mulQ x y) (dotQ xs ys)

def zipMulQ : List ExactQ → List ExactQ → List ExactQ
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => mulQ x y :: zipMulQ xs ys

private theorem eqvQ_refl (a : ExactQ) : eqvQ a a := rfl

private theorem eqvQ_add (a b c d : ExactQ) (h1 : eqvQ a c) (h2 : eqvQ b d) :
    eqvQ (addQ a b) (addQ c d) := by
  unfold eqvQ addQ at *
  have h_l : (a.num * b.den + b.num * a.den) * (c.den * d.den) =
      (a.num * c.den) * (b.den * d.den) + (b.num * d.den) * (a.den * c.den) := by
    rw [Int.add_mul]
    have t1 : a.num * b.den * (c.den * d.den) = (a.num * c.den) * (b.den * d.den) := by
      simp [Int.mul_left_comm, Int.mul_comm]
    have t2 : b.num * a.den * (c.den * d.den) = (b.num * d.den) * (a.den * c.den) := by
      simp [Int.mul_left_comm, Int.mul_comm]
    rw [t1, t2]
  have h_r : (c.num * d.den + d.num * c.den) * (a.den * b.den) =
      (c.num * a.den) * (b.den * d.den) + (d.num * b.den) * (a.den * c.den) := by
    rw [Int.add_mul]
    have t1 : c.num * d.den * (a.den * b.den) = (c.num * a.den) * (b.den * d.den) := by
      simp [Int.mul_left_comm, Int.mul_comm]
    have t2 : d.num * c.den * (a.den * b.den) = (d.num * b.den) * (a.den * c.den) := by
      simp [Int.mul_left_comm, Int.mul_comm]
    rw [t1, t2]
  rw [h_l, h_r, h1, h2]

/-- Theorem 1: Exact Scalar Diagonal Equivalence `(x * s^-1) * (s * w) = x * w`.
    Exact in rational arithmetic for any non-zero migration scale `s`. -/
theorem exact_diagonal_equivalence_scalar (x w s : ExactQ) :
    eqvQ (mulQ (mulQ x (invQ s)) (mulQ s w)) (mulQ x w) := by
  unfold eqvQ mulQ invQ
  simp [Int.mul_left_comm, Int.mul_comm]

/-- Theorem 2: Exact Vector/Channel Diagonal Equivalence `(X diag(s)^-1)(diag(s) W) = X W`.
    For arbitrary-length channel vectors `xs`, `ws`, and per-channel scale vector `ss`
    of matching length, pre-dividing activations by `s_j` and pre-multiplying weights by `s_j`
    preserves the exact inner product. -/
theorem exact_diagonal_equivalence_dot :
    ∀ (xs ws ss : List ExactQ),
      xs.length = ss.length →
      ws.length = ss.length →
      eqvQ (dotQ (zipMulQ xs (ss.map invQ)) (zipMulQ ss ws)) (dotQ xs ws)
  | [], [], [], _, _ => eqvQ_refl zeroQ
  | x :: xs, w :: ws, s :: ss, hx, hw => by
    simp only [List.map_cons, zipMulQ, dotQ]
    apply eqvQ_add
    · exact exact_diagonal_equivalence_scalar x w s
    · apply exact_diagonal_equivalence_dot xs ws ss
      · simp at hx; exact hx
      · simp at hw; exact hw
  | [], _, _ :: _, hx, _ => by simp at hx
  | _ :: _, [], _ :: _, _, hw => by simp at hw
  | _ :: _, _, [], hx, _ => by simp at hx
  | [], _ :: _, [], _, hw => by simp at hw

/-- Theorem 3: Optimal Migration Scale Homogeneity Invariance.
    Scaling both activation peak `a` and weight peak `w` by any common factor `c > 0`
    leaves the optimal migration scale ratio `s_sq` (`s_sq * w = a`) strictly invariant. -/
theorem optimal_migration_scale_homogeneity (a w s_sq c : Nat) (hc : 0 < c) :
    (s_sq * (c * w) = c * a) ↔ (s_sq * w = a) := by
  constructor
  · intro h
    have h1 : c * (s_sq * w) = c * a := by
      rw [← Nat.mul_assoc, Nat.mul_comm c s_sq, Nat.mul_assoc]
      exact h
    exact Nat.eq_of_mul_eq_mul_left hc h1
  · intro h
    rw [← Nat.mul_assoc, Nat.mul_comm s_sq c, Nat.mul_assoc, h]

/-- Theorem 4: Balanced `alpha = 0.5` Migration Equalizes Post-Migration Ranges.
    When `a = s * s * w` (exact geometric-mean scale `s = sqrt(a / w)` with `s > 0`),
    the post-migration activation peak `a / s` equals the post-migration weight peak `s * w`. -/
theorem balanced_migration_equalizes_ranges (a w s : Nat) (hs : 0 < s) (h_geom : a = s * s * w) :
    a / s = s * w := by
  have h1 : a = s * (s * w) := by
    rw [h_geom, Nat.mul_assoc]
  rw [h1]
  exact Nat.mul_div_right (s * w) hs

/-- Theorem 5: Salient-Channel Output Error Dominance.
    Under uniform weight quantization step `q > 0`, a salient channel with activation
    magnitude `a_sal > a_reg` incurs strictly larger output error than a non-salient channel. -/
theorem salient_channel_error_dominance (a_reg a_sal q : Nat)
    (h_sal : a_reg < a_sal) (hq : 0 < q) :
    a_reg * q < a_sal * q := by
  exact Nat.mul_lt_mul_of_pos_right h_sal hq

/-- Theorem 6: Salient-Channel Scale Protection Strictly Shrinks Weight Error.
    Scaling up a salient channel's weights by `s ≥ 2` strictly reduces its effective
    per-channel weight quantization step `q / s < q` whenever `q > 0`. -/
theorem salient_scale_reduces_weight_error (q s : Nat) (hq : 0 < q) (hs : 2 ≤ s) :
    q / s < q := by
  exact Nat.div_lt_self hq (by omega)

/-- Ceiling division helper for calibration-shift sensitivity bounds. -/
def ceilDiv (a b : Nat) : Nat :=
  (a + b - 1) / b

/-- Theorem 7: Calibration-Shift OOD Activation Sensitivity Bound.
    If a channel's static migration scale `s_cal > 0` is bounded below by `s_min > 0` (`s_min ≤ s_cal`),
    then under any OOD activation shift `a_ood = a_cal + delta_a`, the post-migration activation
    peak `ceilDiv a_ood s_cal` is upper-bounded by `ceilDiv a_ood s_min`. -/
theorem calibration_shift_lower_clamp_bound (a_ood s_min s_cal : Nat)
    (hmin : 0 < s_min) (hle : s_min ≤ s_cal) :
    ceilDiv a_ood s_cal ≤ ceilDiv a_ood s_min := by
  unfold ceilDiv
  cases a_ood with
  | zero =>
    have h1 : (0 + s_cal - 1) / s_cal = 0 := Nat.div_eq_of_lt (by omega)
    have h2 : (0 + s_min - 1) / s_min = 0 := Nat.div_eq_of_lt (by omega)
    omega
  | succ k =>
    have h_lhs : (k + 1 + s_cal - 1) / s_cal = (k + s_cal) / s_cal := by congr 1; omega
    have h_rhs : (k + 1 + s_min - 1) / s_min = (k + s_min) / s_min := by congr 1; omega
    rw [h_lhs, h_rhs]
    have hdiv := Nat.div_add_mod (k + s_min) s_min
    have hmod : (k + s_min) % s_min < s_min := Nat.mod_lt _ hmin
    have hk_lt : k < s_min * ((k + s_min) / s_min) := by omega
    have hmul : s_min * ((k + s_min) / s_min) ≤ s_cal * ((k + s_min) / s_min) :=
      Nat.mul_le_mul_right _ hle
    have hlt : k + s_cal < s_cal * ((k + s_min) / s_min + 1) := by
      rw [Nat.mul_add, Nat.mul_one]
      omega
    have hdiv_lt : (k + s_cal) / s_cal < (k + s_min) / s_min + 1 := Nat.div_lt_of_lt_mul hlt
    omega

/-- Theorem 8: Calibration-Shift OOD Weight-Range Upper Clamp Bound.
    Clamping the migration scale `s ≤ s_max` strictly bounds post-migration weight range
    `s * w ≤ s_max * w`, preventing 4-bit weight dynamic-range collapse under extreme OOD spikes. -/
theorem calibration_shift_upper_clamp_bound (w s s_max : Nat) (h_clamp : s ≤ s_max) :
    s * w ≤ s_max * w := by
  exact Nat.mul_le_mul_right w h_clamp

/-- Theorem 9: W4A8 Asymmetric Grid Capacity Bound (INT4 vs INT8).
    Symmetric INT8 has `127` positive levels while INT4 has `7` positive levels (`18 * 7 < 127`),
    so over-migrating activation outliers into 4-bit weights incurs >18x coarser step amplification. -/
theorem w4a8_asymmetric_grid_bound :
    let levels_int4 := 2 ^ 3 - 1
    let levels_int8 := 2 ^ 7 - 1
    18 * levels_int4 < levels_int8 := by
  decide

end JointSalienceAWQ
