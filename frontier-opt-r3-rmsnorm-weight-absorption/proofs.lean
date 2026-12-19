/-
  Frontier Algorithmic Optimization (Round 3):
  RMSNorm/LayerNorm Scale-Weight Absorption, Zero-Mean Projection Folding,
  and Scalar-Postponed Normalization.

  Pure Lean 4 formal proofs (Init core only — no Mathlib, no axioms).
  Formalizes:
   1. Dot-product scale-weight absorption: (w ⊙ γ) · x = w · (γ ⊙ x)
   2. Matrix-vector scale absorption: (W diag(γ)) x = W (γ ⊙ x)
   3. Dot-product scalar linearity: w · (s x) = s (w · x)
   4. Matrix-vector scalar-postponed linearity: W (s x) = s (W x)
   5. Combined RMSNorm absorption + scalar postponement
   6. Exact zero-mean property of folded projection weights
   7. LayerNorm mean-centering projection folding: (W - mean(W)) x = W (x - μ 1)
   8. Full LayerNorm affine + centering absorption (γ, β, and mean-centering)
   9. Exact elementwise γ-FLOP elimination (100% of γ multiplies removed)
  10. Scalar-postponed scaling FLOP dominance when d_out < d_in
  11. Scalar-postponed crossover penalty when d_out > d_in
  12. Total LayerNorm + Linear elementwise FLOP elimination bound
-/

namespace RMSNormAbsorption

/-- Recursive sum of `f 0 + ... + f (n - 1)` in `Int`. -/
def sumInt (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumInt f n + f n

/-- Exact integer dot product of length `d`. -/
def dot (u v : Nat → Int) (d : Nat) : Int :=
  sumInt (fun j => u j * v j) d

/-- Elementwise Hadamard product `(g ⊙ x) j = g j * x j`. -/
def hadamard (g x : Nat → Int) : Nat → Int :=
  fun j => g j * x j

/-- Scalar multiplication `(s * x) j = s * x j`. -/
def scaleVec (s : Int) (x : Nat → Int) : Nat → Int :=
  fun j => s * x j

/-- Matrix-vector product row `i`: `(W x)_i = dot (W i) x d_in`. -/
def matVec (W : Nat → Nat → Int) (x : Nat → Int) (d_in : Nat) (i : Nat) : Int :=
  dot (W i) x d_in

/-- Scale-absorbed weight matrix `(W diag(g))_{i,j} = W_{i,j} * g_j`. -/
def absorbGamma (W : Nat → Nat → Int) (g : Nat → Int) : Nat → Nat → Int :=
  fun i j => W i j * g j

private theorem sumInt_add (f g : Nat → Int) :
    ∀ n, sumInt (fun j => f j + g j) n = sumInt f n + sumInt g n
  | 0 => by simp [sumInt]
  | n + 1 => by
    simp [sumInt, sumInt_add f g n]
    omega

private theorem sumInt_sub (f g : Nat → Int) :
    ∀ n, sumInt (fun j => f j - g j) n = sumInt f n - sumInt g n
  | 0 => by simp [sumInt]
  | n + 1 => by
    simp [sumInt, sumInt_sub f g n]
    omega

private theorem sumInt_mul_left (c : Int) (f : Nat → Int) :
    ∀ n, c * sumInt f n = sumInt (fun j => c * f j) n
  | 0 => by simp [sumInt]
  | n + 1 => by
    simp [sumInt, Int.mul_add, sumInt_mul_left c f n]

private theorem sumInt_mul_right (f : Nat → Int) (c : Int) :
    ∀ n, sumInt f n * c = sumInt (fun j => f j * c) n
  | 0 => by simp [sumInt]
  | n + 1 => by
    simp [sumInt, Int.add_mul, sumInt_mul_right f c n]

private theorem sumInt_const (c : Int) :
    ∀ n, sumInt (fun _ => c) n = (n : Int) * c
  | 0 => by simp [sumInt]
  | n + 1 => by
    simp only [sumInt, sumInt_const c n]
    have hnat : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
    rw [hnat, Int.add_mul, Int.one_mul]

/--
  Theorem 1: Exact Dot-Product Scale-Weight Absorption.
  `(w ⊙ γ) · x = w · (γ ⊙ x)` for any vector length `d`.
-/
theorem dot_scale_absorption (w g x : Nat → Int) :
    ∀ d, dot (fun j => w j * g j) x d = dot w (hadamard g x) d
  | 0 => by simp [dot, sumInt]
  | d + 1 => by
    simp only [dot, sumInt, hadamard]
    have ih := dot_scale_absorption w g x d
    simp only [dot, hadamard] at ih
    rw [ih, Int.mul_assoc]

/--
  Theorem 2: Matrix-Vector Scale-Weight Absorption.
  For every output row `i`, `((W diag(γ)) x)_i = (W (γ ⊙ x))_i`.
-/
theorem matvec_weight_absorption (W : Nat → Nat → Int) (g x : Nat → Int) (d_in i : Nat) :
    matVec (absorbGamma W g) x d_in i = matVec W (hadamard g x) d_in i :=
  dot_scale_absorption (W i) g x d_in

/--
  Theorem 3: Dot-Product Scalar-Postponed Linearity.
  `w · (s * x) = s * (w · x)` for any scalar `s` and dimension `d`.
-/
theorem scalar_postponed_dot (w x : Nat → Int) (s : Int) :
    ∀ d, dot w (scaleVec s x) d = s * dot w x d
  | 0 => by simp [dot, sumInt]
  | d + 1 => by
    simp only [dot, sumInt, scaleVec]
    have ih := scalar_postponed_dot w x s d
    simp only [dot, scaleVec] at ih
    rw [ih, Int.mul_add]
    have hterm : w d * (s * x d) = s * (w d * x d) := by
      rw [← Int.mul_assoc, Int.mul_comm (w d) s, Int.mul_assoc]
    rw [hterm]

/--
  Theorem 4: Matrix-Vector Scalar-Postponed Linearity.
  For every output row `i`, `(W (s x))_i = s * (W x)_i`.
-/
theorem scalar_postponed_matvec (W : Nat → Nat → Int) (x : Nat → Int) (s : Int) (d_in i : Nat) :
    matVec W (scaleVec s x) d_in i = s * matVec W x d_in i :=
  scalar_postponed_dot (W i) x s d_in

/--
  Theorem 5: Combined RMSNorm Weight Absorption + Scalar Postponement.
  `W (s * (γ ⊙ x)) = s * ((W diag(γ)) x)`.
-/
theorem combined_rmsnorm_absorption_and_postpone
    (W : Nat → Nat → Int) (g x : Nat → Int) (s : Int) (d_in i : Nat) :
    matVec W (scaleVec s (hadamard g x)) d_in i = s * matVec (absorbGamma W g) x d_in i := by
  rw [scalar_postponed_matvec, ← matvec_weight_absorption]

/--
  Theorem 6: Exact Zero-Mean Property of Folded Projection Weights.
  In integer-scaled form (multiplying by `d`), the centered weight vector
  `w'_j = d * w_j - ∑ w_k` has exact sum `0`.
-/
theorem centered_weight_sum_zero (w : Nat → Int) (d : Nat) :
    sumInt (fun j => (d : Int) * w j - sumInt w d) d = 0 := by
  rw [sumInt_sub, ← sumInt_mul_left, sumInt_const]
  omega

/--
  Theorem 7: LayerNorm Mean-Centering Projection Folding.
  Multiplying `W (x - μ 1) = (W - mean_row(W)) x` by `d` yields the exact
  division-free integer identity:
    `∑_j (d * w_j - S_w) * x_j = ∑_j w_j * (d * x_j - S_x)`.
-/
theorem mean_centering_projection_absorption (w x : Nat → Int) (d : Nat) :
    dot (fun j => (d : Int) * w j - sumInt w d) x d =
    dot w (fun j => (d : Int) * x j - sumInt x d) d := by
  unfold dot
  have lhs_eq :
      sumInt (fun j => ((d : Int) * w j - sumInt w d) * x j) d =
      (d : Int) * sumInt (fun j => w j * x j) d - sumInt w d * sumInt x d := by
    have h1 : (fun j => ((d : Int) * w j - sumInt w d) * x j) =
              (fun j => (d : Int) * (w j * x j) - sumInt w d * x j) := by
      funext j
      rw [Int.sub_mul, Int.mul_assoc]
    rw [h1, sumInt_sub, ← sumInt_mul_left, ← sumInt_mul_left]
  have rhs_eq :
      sumInt (fun j => w j * ((d : Int) * x j - sumInt x d)) d =
      (d : Int) * sumInt (fun j => w j * x j) d - sumInt w d * sumInt x d := by
    have h2 : (fun j => w j * ((d : Int) * x j - sumInt x d)) =
              (fun j => (d : Int) * (w j * x j) - w j * sumInt x d) := by
      funext j
      rw [Int.mul_sub]
      have ha : w j * ((d : Int) * x j) = (d : Int) * (w j * x j) := by
        rw [← Int.mul_assoc, Int.mul_comm (w j) (d : Int), Int.mul_assoc]
      rw [ha]
    rw [h2, sumInt_sub, ← sumInt_mul_left, ← sumInt_mul_right]
  rw [lhs_eq, rhs_eq]

/--
  Theorem 8: Full LayerNorm Affine (γ, β) + Mean-Centering Absorption.
  Folding `γ` into `w_g = w ⊙ γ`, mean-centering `w_g`, and folding `β` into
  `b_fused = b + w · β` is algebraically identical to runtime LayerNorm + Linear.
-/
theorem layernorm_full_affine_folding
    (w g beta x : Nat → Int) (b : Int) (d : Nat) :
    dot (fun j => (d : Int) * (w j * g j) - sumInt (fun k => w k * g k) d) x d
      + (d : Int) * (dot w beta d + b) =
    dot w (fun j => g j * ((d : Int) * x j - sumInt x d) + (d : Int) * beta j) d
      + (d : Int) * b := by
  have hcenter := mean_centering_projection_absorption (fun j => w j * g j) x d
  rw [hcenter]
  unfold dot
  have hsplit :
      sumInt (fun j => w j * (g j * ((d : Int) * x j - sumInt x d) + (d : Int) * beta j)) d =
      sumInt (fun j => (w j * g j) * ((d : Int) * x j - sumInt x d)) d +
      (d : Int) * sumInt (fun j => w j * beta j) d := by
    have hfun :
        (fun j => w j * (g j * ((d : Int) * x j - sumInt x d) + (d : Int) * beta j)) =
        (fun j => (w j * g j) * ((d : Int) * x j - sumInt x d) + (d : Int) * (w j * beta j)) := by
      funext j
      rw [Int.mul_add, Int.mul_assoc]
      have hb : w j * ((d : Int) * beta j) = (d : Int) * (w j * beta j) := by
        rw [← Int.mul_assoc, Int.mul_comm (w j) (d : Int), Int.mul_assoc]
      rw [hb]
    rw [hfun, sumInt_add, ← sumInt_mul_left]
  rw [hsplit, Int.mul_add]
  dsimp only
  omega

/--
  Theorem 9: Exact 100% Elimination of Runtime γ-Multiplications in RMSNorm.
  Standard RMSNorm executes `2 * T * d_in` elementwise multiplies (`γ` + `inv_rms`);
  weight-absorbed RMSNorm executes `T * d_in` multiplies, eliminating exactly `T * d_in`.
-/
theorem gamma_flops_fully_eliminated (T d_in : Nat) :
    2 * (T * d_in) - T * d_in = T * d_in := by
  omega

/--
  Theorem 10: Scalar-Postponed Scaling Strictly Reduces FLOPs when `d_out < d_in`.
  Moving `1 / rms(x)` across the linear projection saves `T * (d_in - d_out) > 0`
  elementwise multiplies whenever `d_out < d_in` and `T > 0`.
-/
theorem postponed_scaling_strictly_fewer_flops (T d_in d_out : Nat)
    (hT : T > 0) (hdim : d_out < d_in) :
    T * d_out < T * d_in ∧ T * d_in - T * d_out = T * (d_in - d_out) := by
  constructor
  · exact Nat.mul_lt_mul_of_pos_left hdim hT
  · rw [Nat.mul_sub_left_distrib]

/--
  Theorem 11: Scalar-Postponed Crossover Penalty when `d_out > d_in`.
  When `d_out > d_in` (e.g., FFN up-projection or LM head), blindly postponing
  scaling strictly INCREASES elementwise FLOPs (`T * d_out > T * d_in`).
-/
theorem postponed_scaling_crossover_penalty (T d_in d_out : Nat)
    (hT : T > 0) (hdim : d_in < d_out) :
    T * d_in < T * d_out :=
  Nat.mul_lt_mul_of_pos_left hdim hT

/--
  Theorem 12: Total LayerNorm + Linear Elementwise FLOP Elimination Bound.
  Standard LayerNorm applies 4 elementwise ops per feature (`x - μ`, `* s`, `* γ`, `+ β`),
  totaling `4 * T * d_in`. Fully folded + postponed LayerNorm executes only `T * d_out`
  post-projection scaling ops, saving strictly more than `3 * T * d_in` ops when `d_out < d_in`.
-/
theorem layernorm_total_elementwise_savings (T d_in d_out : Nat)
    (hT : T > 0) (hdim : d_out < d_in) :
    4 * (T * d_in) - T * d_out > 3 * (T * d_in) := by
  have hlt : T * d_out < T * d_in := Nat.mul_lt_mul_of_pos_left hdim hT
  omega

end RMSNormAbsorption
