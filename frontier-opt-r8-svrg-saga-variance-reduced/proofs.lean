/-
  Formal Proofs for SVRG & SAGA Variance-Reduced Stochastic Gradient Optimization
  (`frontier-opt-r8-svrg-saga-variance-reduced`).

  Pure Lean 4 Init only (no external libraries, no admitted goals, no custom assumptions).
  Formalizes (12 theorems):
    1. Finite-sum additivity (`sumRange_add`)
    2. Finite-sum subtraction (`sumRange_sub`)
    3. Finite-sum constant scaling (`sumRange_const`)
    4. Exact unbiasedness of SVRG/SAGA control-variate estimator (`E[v_t] = grad F(x_t)`)
    5. Exact zero-variance fixed point at optimum (`x_t = x_tilde = x* => v_t = 0`)
    6. Zero total squared norm (variance = 0) of SVRG/SAGA estimator at optimum
    7. Exact finite-sample variance decomposition (`E[(X - E[X])^2] = E[X^2] - E[X]^2`)
    8. Non-negativity of variance and second-moment lower bound (`E[X]^2 <= E[X^2]`)
    9. Exact O(1) incremental SAGA gradient-table update identity
   10. Strict gradient-oracle complexity collapse: `(n + kappa) < n * kappa`
   11. SVRG epoch oracle cost strictly beats `m` full-batch GD steps
   12. SAGA table memory vs SVRG snapshot memory trade-off (`2 * d < n * d`)
-/

namespace SVRGSAGAVarianceReduced

/-- Finite sum over `0 .. n-1` of an `Int`-valued sequence. -/
def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumRange n f + f n

/-- Scaled SVRG/SAGA control-variate estimator for sample `i`:
    `n * v_i = n * (g_cur i - g_snap i) + sumRange n g_snap`
    (dividing by `n` yields `v_i = g_cur i - g_snap i + (1/n) ∑_j g_snap j`). -/
def svrgScaledEst (n : Nat) (g_cur g_snap : Nat → Int) (i : Nat) : Int :=
  (n : Int) * (g_cur i - g_snap i) + sumRange n g_snap

/-- Helper: pointwise congruence for `sumRange`. -/
private theorem sumRange_congr (m : Nat) (f g : Nat → Int) (h : ∀ i, f i = g i) :
    sumRange m f = sumRange m g := by
  induction m with
  | zero => rfl
  | succ k ih => simp only [sumRange, ih, h]

/-- Helper: `sumRange m (fun _ => 0) = 0` for any `m`. -/
private theorem sumRange_zero (m : Nat) : sumRange m (fun _ => 0) = 0 := by
  induction m with
  | zero => rfl
  | succ k ih => simp only [sumRange, ih, Int.add_zero]

/-- Helper: constant left-factor pulls out of `sumRange`. -/
private theorem sumRange_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    c * sumRange n f = sumRange n (fun i => c * f i) := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih => simp only [sumRange, Int.mul_add, ih]

/-- Theorem 1: Finite-sum additivity over `Int`. -/
theorem sumRange_add (n : Nat) (f g : Nat → Int) :
    sumRange n (fun i => f i + g i) = sumRange n f + sumRange n g := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih => simp only [sumRange, ih]; omega

/-- Theorem 2: Finite-sum subtraction over `Int`. -/
theorem sumRange_sub (n : Nat) (f g : Nat → Int) :
    sumRange n (fun i => f i - g i) = sumRange n f - sumRange n g := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih => simp only [sumRange, ih]; omega

/-- Theorem 3: Finite sum of a constant `c` over `n` terms equals `n * c`. -/
theorem sumRange_const (n : Nat) (c : Int) :
    sumRange n (fun _ => c) = (n : Int) * c := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih =>
    simp only [sumRange, ih, Int.natCast_succ, Int.add_mul, Int.one_mul]

/-- Theorem 4: Exact unbiasedness of the SVRG/SAGA control-variate estimator.
    Summing `svrgScaledEst` uniformly over all `n` samples yields `n * sumRange n g_cur`
    (dividing by `n^2` gives exact `E[v_t] = grad F(x_t)`). -/
theorem svrg_saga_unbiased_exact (n : Nat) (g_cur g_snap : Nat → Int) :
    sumRange n (fun i => svrgScaledEst n g_cur g_snap i) =
    (n : Int) * sumRange n g_cur := by
  unfold svrgScaledEst
  rw [sumRange_add, sumRange_const, ← sumRange_mul_left, sumRange_sub, Int.mul_sub]
  omega

/-- Theorem 5: Exact zero-variance fixed point at the optimum `x_t = x_tilde = x*`.
    When `g_cur = g_snap` and full gradient vanishes (`sumRange n g_snap = 0`),
    every individual sample estimator `v_i` is identically `0`. -/
theorem svrg_zero_variance_fixed_point
    (n : Nat) (g_star : Nat → Int) (hopt : sumRange n g_star = 0) (i : Nat) :
    svrgScaledEst n g_star g_star i = 0 := by
  unfold svrgScaledEst
  rw [hopt, Int.sub_self, Int.mul_zero, Int.add_zero]

/-- Theorem 6: Zero total squared norm (exact zero variance) of SVRG/SAGA at the optimum. -/
theorem svrg_fixed_point_sum_sq_zero
    (n : Nat) (g_star : Nat → Int) (hopt : sumRange n g_star = 0) :
    sumRange n (fun i => svrgScaledEst n g_star g_star i * svrgScaledEst n g_star g_star i) = 0 := by
  have hzero : ∀ i, svrgScaledEst n g_star g_star i * svrgScaledEst n g_star g_star i = 0 := by
    intro i
    rw [svrg_zero_variance_fixed_point n g_star hopt i]
    rfl
  rw [sumRange_congr n _ (fun _ => 0) hzero, sumRange_zero]

/-- Theorem 7: Exact finite-sample variance decomposition (`E[(X - E[X])^2] = E[X^2] - E[X]^2`).
    With `S = sumRange n X`, `∑_i (n * X_i - S)^2 = n * (n * ∑_i X_i^2 - S^2)`
    (dividing both sides by `n^3` recovers exact `Var(X) = E[X^2] - (E[X])^2`). -/
theorem variance_decomposition_exact (n : Nat) (X : Nat → Int) :
    let S := sumRange n X
    sumRange n (fun i => ((n : Int) * X i - S) * ((n : Int) * X i - S)) =
    (n : Int) * ((n : Int) * sumRange n (fun i => X i * X i) - S * S) := by
  dsimp only
  have hexp : ∀ i,
      ((n : Int) * X i - sumRange n X) * ((n : Int) * X i - sumRange n X) =
      ((n : Int) * (n : Int)) * (X i * X i) - (2 * (n : Int) * sumRange n X) * X i +
        sumRange n X * sumRange n X := by
    intro i
    simp only [Int.sub_mul, Int.mul_sub]
    have h1 : (n : Int) * X i * ((n : Int) * X i) = (n : Int) * (n : Int) * (X i * X i) := by
      rw [Int.mul_assoc, Int.mul_left_comm (X i) (n : Int) (X i), ← Int.mul_assoc]
    have h2 : sumRange n X * ((n : Int) * X i) = (n : Int) * sumRange n X * X i := by
      rw [← Int.mul_assoc, Int.mul_comm (sumRange n X) (n : Int)]
    have h3 : (n : Int) * X i * sumRange n X = (n : Int) * sumRange n X * X i := by
      rw [Int.mul_assoc, Int.mul_comm (X i) (sumRange n X), ← Int.mul_assoc]
    have h4 : 2 * (n : Int) * sumRange n X * X i =
        (n : Int) * sumRange n X * X i + (n : Int) * sumRange n X * X i := by
      have h2eq : (2 : Int) = 1 + 1 := rfl
      rw [h2eq, Int.add_mul, Int.one_mul, Int.add_mul, Int.add_mul]
    omega
  rw [sumRange_congr n _ _ hexp, sumRange_add, sumRange_sub, sumRange_const,
      ← sumRange_mul_left, ← sumRange_mul_left, Int.mul_sub]
  have ha : (n : Int) * ((n : Int) * sumRange n (fun i => X i * X i)) =
      (n : Int) * (n : Int) * sumRange n (fun i => X i * X i) := (Int.mul_assoc ..).symm
  have hb : 2 * (n : Int) * sumRange n X * sumRange n X =
      (n : Int) * (sumRange n X * sumRange n X) + (n : Int) * (sumRange n X * sumRange n X) := by
    have h2eq : (2 : Int) = 1 + 1 := rfl
    rw [h2eq, Int.add_mul, Int.one_mul, Int.add_mul, Int.add_mul, Int.mul_assoc]
  omega

/-- Helper: sum of squares over `Int` is non-negative. -/
private theorem sumRange_sq_nonneg (m : Nat) (f : Nat → Int) :
    0 ≤ sumRange m (fun i => f i * f i) := by
  induction m with
  | zero => simp [sumRange]
  | succ k ih =>
    simp only [sumRange]
    have hsq : 0 ≤ f k * f k := by
      rcases Int.le_total 0 (f k) with h | h
      · exact Int.mul_nonneg h h
      · have hneg : 0 ≤ -(f k) := by omega
        have heq : f k * f k = (-(f k)) * (-(f k)) := by rw [Int.neg_mul_neg]
        rw [heq]
        exact Int.mul_nonneg hneg hneg
    omega

/-- Theorem 8: Variance non-negativity and second-moment lower bound (`E[X]^2 <= E[X^2]`).
    For `n ≥ 1`, `S^2 ≤ n * ∑_i X_i^2`. -/
theorem variance_nonnegative_and_second_moment_bound (n : Nat) (hn : 1 ≤ n) (X : Nat → Int) :
    let S := sumRange n X
    0 ≤ sumRange n (fun i => ((n : Int) * X i - S) * ((n : Int) * X i - S)) ∧
    S * S ≤ (n : Int) * sumRange n (fun i => X i * X i) := by
  dsimp only
  have hnn := sumRange_sq_nonneg n (fun i => (n : Int) * X i - sumRange n X)
  have hdec := variance_decomposition_exact n X
  dsimp only at hdec
  have hnn2 : 0 ≤ (n : Int) * ((n : Int) * sumRange n (fun i => X i * X i) - sumRange n X * sumRange n X) := by
    rw [← hdec]; exact hnn
  have hnpos : (0 : Int) < (n : Int) := by omega
  have hle : sumRange n X * sumRange n X ≤ (n : Int) * sumRange n (fun i => X i * X i) := by
    if h : sumRange n X * sumRange n X ≤ (n : Int) * sumRange n (fun i => X i * X i) then
      exact h
    else
      have hp : 0 < -( (n : Int) * sumRange n (fun i => X i * X i) - sumRange n X * sumRange n X ) := by omega
      have hpos := Int.mul_pos hnpos hp
      rw [Int.mul_neg] at hpos
      omega
  exact ⟨hnn, hle⟩

/-- Theorem 9: Exact O(1) incremental SAGA gradient-table update identity.
    Replacing entry `k < n` in `table` from `table k` to `new_g` shifts `sumRange n`
    by exactly `new_g - table k`. -/
theorem saga_incremental_table_update_exact
    (n k : Nat) (hk : k < n) (table : Nat → Int) (new_g : Int) :
    sumRange n (fun i => if i == k then new_g else table i) =
    sumRange n table - table k + new_g := by
  induction n with
  | zero => omega
  | succ m ih =>
    simp only [sumRange]
    by_cases hkm : k = m
    · subst hkm
      have hsame : sumRange k (fun i => if i == k then new_g else table i) = sumRange k table := by
        have hlt : ∀ j, j ≤ k → sumRange j (fun i => if i == k then new_g else table i) = sumRange j table := by
          intro j hj
          induction j with
          | zero => rfl
          | succ r ihr =>
            have hne : (r == k) = false := by
              simp [beq_eq_false_iff_ne]; omega
            simp only [sumRange, hne, Bool.false_eq_true, ↓reduceIte, ihr (by omega)]
        exact hlt k (Nat.le_refl k)
      have heq : (k == k) = true := beq_self_eq_true k
      simp only [hsame, heq, ↓reduceIte]
      omega
    · have hne : (m == k) = false := by
        simp [beq_eq_false_iff_ne]; omega
      have hlt : k < m := by omega
      simp only [hne, Bool.false_eq_true, ↓reduceIte, ih hlt]
      omega

/-- Theorem 10: Strict gradient-oracle complexity collapse from Full-Batch GD `O(n * kappa)`
    to SVRG/SAGA `O(n + kappa)` whenever `n ≥ 2, kappa ≥ 3` (or `n ≥ 3, kappa ≥ 2`). -/
theorem oracle_complexity_collapse_strict (n kappa : Nat) (hn : 2 ≤ n) (hk : 3 ≤ kappa) :
    n + kappa < n * kappa := by
  have h1 : 2 * kappa ≤ n * kappa := Nat.mul_le_mul_right kappa hn
  have h2 : n * 3 ≤ n * kappa := Nat.mul_le_mul_left n hk
  omega

/-- Theorem 11: One SVRG epoch (`n + 2 * m` gradient evals) strictly beats `m` Full-Batch GD
    iterations (`m * n` gradient evals) whenever `m ≥ 3` and `n ≥ 4`. -/
theorem svrg_epoch_oracle_cost_exact (n m : Nat) (hn : 4 ≤ n) (hm : 3 ≤ m) :
    n + 2 * m < m * n := by
  have h1 : 3 * n ≤ m * n := Nat.mul_le_mul_right n hm
  have h2 : m * 4 ≤ m * n := Nat.mul_le_mul_left m hn
  omega

/-- Theorem 12: SAGA gradient-table memory (`n * d`) vs SVRG snapshot memory (`2 * d`).
    For `n ≥ 3, d ≥ 1`, SVRG auxiliary memory is strictly smaller than SAGA's table. -/
theorem saga_memory_vs_svrg_snapshot_bound (n d : Nat) (hn : 3 ≤ n) (hd : 1 ≤ d) :
    2 * d < n * d := by
  exact Nat.mul_lt_mul_of_pos_right (by omega) hd

end SVRGSAGAVarianceReduced
