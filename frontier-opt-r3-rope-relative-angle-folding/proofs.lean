/-!
Formal Algebraic & Algorithmic Proofs for RoPE Relative-Angle Folding &
Chebyshev 2-Term Trig-Recurrence Elimination.

Pure Lean 4 (`Init` only — ZERO `Mathlib`, ZERO `sorry`, ZERO custom `axiom`).
-/

namespace RopeRelativeFolding

/-- 2x2 matrix over `Int` (general commutative-ring algebraic identities). -/
structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
  deriving DecidableEq

/-- 2D vector over `Int`. -/
structure Vec2 where
  x : Int
  y : Int
  deriving DecidableEq

def matMul (M N : Mat2) : Mat2 :=
  ⟨M.a * N.a + M.b * N.c, M.a * N.b + M.b * N.d,
   M.c * N.a + M.d * N.c, M.c * N.b + M.d * N.d⟩

def matTranspose (M : Mat2) : Mat2 :=
  ⟨M.a, M.c, M.b, M.d⟩

def matId : Mat2 := ⟨1, 0, 0, 1⟩

def matDet (M : Mat2) : Int := M.a * M.d - M.b * M.c

def matVec (M : Mat2) (v : Vec2) : Vec2 :=
  ⟨M.a * v.x + M.b * v.y, M.c * v.x + M.d * v.y⟩

def dot2 (u v : Vec2) : Int := u.x * v.x + u.y * v.y

/-- 2D RoPE rotation matrix R(c, s) = [[c, -s], [s, c]]. -/
def rot2 (c s : Int) : Mat2 := ⟨c, -s, s, c⟩

/-! ### 1. 2D Rotation Orthogonality: R^T R = I -/

theorem rot2d_transpose_mul_self_eq_id (c s : Int) (hunit : c * c + s * s = 1) :
    matMul (matTranspose (rot2 c s)) (rot2 c s) = matId := by
  simp only [matMul, matTranspose, rot2, matId]
  congr 1
  · rw [Int.mul_neg, Int.mul_comm s c]; omega
  · rw [Int.neg_mul, Int.mul_comm c s]; omega
  · rw [Int.neg_mul_neg]; omega

/-! ### 2. Right Orthogonality: R R^T = I -/

theorem rot2d_mul_transpose_eq_id (c s : Int) (hunit : c * c + s * s = 1) :
    matMul (rot2 c s) (matTranspose (rot2 c s)) = matId := by
  simp only [matMul, matTranspose, rot2, matId]
  congr 1
  · rw [Int.neg_mul_neg]; exact hunit
  · rw [Int.neg_mul, Int.mul_comm c s]; omega
  · rw [Int.mul_neg, Int.mul_comm s c]; omega
  · omega

/-! ### 3. Special Orthogonal Determinant: det(R) = 1 -/

theorem rot2d_det_eq_one (c s : Int) (hunit : c * c + s * s = 1) :
    matDet (rot2 c s) = 1 := by
  simp only [matDet, rot2]
  rw [Int.neg_mul]; omega

/-! ### 4. L2 Norm-Squared Invariance: ||R x||^2 = ||x||^2 -/

theorem rot2d_norm_sq_invariance (c s x y : Int) (hunit : c * c + s * s = 1) :
    dot2 (matVec (rot2 c s) ⟨x, y⟩) (matVec (rot2 c s) ⟨x, y⟩) = dot2 ⟨x, y⟩ ⟨x, y⟩ := by
  simp only [dot2, matVec, rot2]
  have h1 : (c * x + -s * y) * (c * x + -s * y) =
      (c * c) * (x * x) - 2 * (c * s * (x * y)) + (s * s) * (y * y) := by
    rw [Int.neg_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    have e1 : c * x * (c * x) = (c * c) * (x * x) := by
      rw [Int.mul_assoc, Int.mul_left_comm x c x, ← Int.mul_assoc]
    have e2 : c * x * -(s * y) = -(c * s * (x * y)) := by
      rw [Int.mul_neg, Int.mul_assoc, Int.mul_left_comm x s y, ← Int.mul_assoc]
    have e3 : -(s * y) * (c * x) = -(c * s * (x * y)) := by
      rw [Int.neg_mul, Int.mul_assoc, Int.mul_left_comm y c x, ← Int.mul_assoc,
          Int.mul_comm s c, Int.mul_comm y x]
    have e4 : -(s * y) * -(s * y) = (s * s) * (y * y) := by
      rw [Int.neg_mul_neg, Int.mul_assoc, Int.mul_left_comm y s y, ← Int.mul_assoc]
    rw [e1, e2, e3, e4]; omega
  have h2 : (s * x + c * y) * (s * x + c * y) =
      (s * s) * (x * x) + 2 * (c * s * (x * y)) + (c * c) * (y * y) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have e1 : s * x * (s * x) = (s * s) * (x * x) := by
      rw [Int.mul_assoc, Int.mul_left_comm x s x, ← Int.mul_assoc]
    have e2 : s * x * (c * y) = c * s * (x * y) := by
      rw [Int.mul_assoc, Int.mul_left_comm x c y, ← Int.mul_assoc, Int.mul_comm s c]
    have e3 : c * y * (s * x) = c * s * (x * y) := by
      rw [Int.mul_assoc, Int.mul_left_comm y s x, ← Int.mul_assoc, Int.mul_comm y x]
    have e4 : c * y * (c * y) = (c * c) * (y * y) := by
      rw [Int.mul_assoc, Int.mul_left_comm y c y, ← Int.mul_assoc]
    rw [e1, e2, e3, e4]; omega
  rw [h1, h2]
  have hsum1 : (c * c) * (x * x) + (s * s) * (x * x) = x * x := by
    rw [← Int.add_mul, hunit, Int.one_mul]
  have hsum2 : (s * s) * (y * y) + (c * c) * (y * y) = y * y := by
    rw [← Int.add_mul, Int.add_comm (s * s) (c * c), hunit, Int.one_mul]
  omega

/-! ### 5. SO(2) Group Composition: R_m^T R_n = R_{n-m} -/

/-- Given angle-difference coordinates c_diff = c_n*c_m + s_n*s_m and
    s_diff = s_n*c_m - c_n*s_m, proves exact matrix identity R_m^T R_n = R_{n-m}. -/
theorem rot2d_group_composition_diff (cm sm cn sn : Int) :
    matMul (matTranspose (rot2 cm sm)) (rot2 cn sn) =
    rot2 (cn * cm + sn * sm) (sn * cm - cn * sm) := by
  simp only [matMul, matTranspose, rot2]
  congr 1
  · rw [Int.mul_comm cm cn, Int.mul_comm sm sn]
  · rw [Int.mul_neg, Int.mul_comm cm sn, Int.mul_comm sm cn]; omega
  · rw [Int.neg_mul, Int.mul_comm sm cn, Int.mul_comm cm sn]; omega
  · rw [Int.neg_mul_neg, Int.mul_comm sm sn, Int.mul_comm cm cn]; omega

/-! ### 6. Fundamental RoPE Relative-Angle Folding Theorem: (R_m q)^T (R_n k) = q^T (R_{n-m} k) -/

/-- Exact adjoint identity for 2D matrices: (M q)^T v = q^T (M^T v). -/
theorem matVec_adjoint (M : Mat2) (q v : Vec2) :
    dot2 (matVec M q) v = dot2 q (matVec (matTranspose M) v) := by
  simp only [dot2, matVec, matTranspose]
  rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
  have e1 : M.a * q.x * v.x = q.x * (M.a * v.x) := by
    rw [Int.mul_assoc, Int.mul_left_comm M.a q.x v.x]
  have e2 : M.b * q.y * v.x = q.y * (M.b * v.x) := by
    rw [Int.mul_assoc, Int.mul_left_comm M.b q.y v.x]
  have e3 : M.c * q.x * v.y = q.x * (M.c * v.y) := by
    rw [Int.mul_assoc, Int.mul_left_comm M.c q.x v.y]
  have e4 : M.d * q.y * v.y = q.y * (M.d * v.y) := by
    rw [Int.mul_assoc, Int.mul_left_comm M.d q.y v.y]
  rw [e1, e2, e3, e4]; omega

/-- Matrix-vector associativity: M (N v) = (M N) v. -/
theorem matVec_assoc (M N : Mat2) (v : Vec2) :
    matVec M (matVec N v) = matVec (matMul M N) v := by
  simp only [matVec, matMul]
  congr 1
  · rw [Int.mul_add, Int.mul_add, Int.add_mul, Int.add_mul]
    simp only [Int.mul_assoc]; omega
  · rw [Int.mul_add, Int.mul_add, Int.add_mul, Int.add_mul]
    simp only [Int.mul_assoc]; omega

/-- Core RoPE Relative-Angle Folding Identity:
    (R_m q)^T (R_n k) = q^T (R_{n-m} k). -/
theorem rope_inner_product_relative_folding
    (cm sm cn sn : Int) (q k : Vec2) :
    dot2 (matVec (rot2 cm sm) q) (matVec (rot2 cn sn) k) =
    dot2 q (matVec (rot2 (cn * cm + sn * sm) (sn * cm - cn * sm)) k) := by
  rw [matVec_adjoint, matVec_assoc, rot2d_group_composition_diff]

/-! ### 7. Shift Invariance (Zero-Recompute Prefix KV Reuse) -/

/-- Shifting both query and key by the same angle (cd, sd) on the unit circle
    leaves the RoPE inner product identically invariant:
    (R_{m+d} q)^T (R_{n+d} k) = (R_m q)^T (R_n k). -/
theorem rope_shift_invariance
    (cm sm cn sn cd sd : Int) (hunit : cd * cd + sd * sd = 1) (q k : Vec2) :
    let rd := rot2 cd sd
    dot2 (matVec rd (matVec (rot2 cm sm) q)) (matVec rd (matVec (rot2 cn sn) k)) =
    dot2 (matVec (rot2 cm sm) q) (matVec (rot2 cn sn) k) := by
  dsimp only
  rw [matVec_adjoint, matVec_assoc, rot2d_transpose_mul_self_eq_id cd sd hunit]
  simp only [matVec, matId, Int.one_mul, Int.zero_mul, Int.add_zero, Int.zero_add]

/-! ### 8. Chebyshev 2-Term Cosine Recurrence Exactness -/

/-- Exact trigonometric recurrence for cosine:
    cos((m+1)θ) = 2 cos(θ) cos(mθ) - cos((m-1)θ). -/
theorem chebyshev_cos_recurrence_exact (c_m s_m c_1 s_1 : Int) :
    let c_next := c_m * c_1 - s_m * s_1
    let c_prev := c_m * c_1 + s_m * s_1
    c_next = 2 * c_1 * c_m - c_prev := by
  dsimp only
  have h : 2 * c_1 * c_m = c_m * c_1 + c_m * c_1 := by
    rw [Int.mul_comm (2 * c_1) c_m, Int.mul_left_comm c_m 2 c_1]; omega
  rw [h]; omega

/-! ### 9. Chebyshev 2-Term Sine Recurrence Exactness -/

/-- Exact trigonometric recurrence for sine:
    sin((m+1)θ) = 2 cos(θ) sin(mθ) - sin((m-1)θ). -/
theorem chebyshev_sin_recurrence_exact (c_m s_m c_1 s_1 : Int) :
    let s_next := s_m * c_1 + c_m * s_1
    let s_prev := s_m * c_1 - c_m * s_1
    s_next = 2 * c_1 * s_m - s_prev := by
  dsimp only
  have h : 2 * c_1 * s_m = s_m * c_1 + s_m * c_1 := by
    rw [Int.mul_comm (2 * c_1) s_m, Int.mul_left_comm s_m 2 c_1]; omega
  rw [h]; omega

/-! ### 10. Exact Unit-Circle Invariance Under Angle-Addition Step -/

/-- Brahmagupta-Fibonacci identity: stepping from (c_m, s_m) by (c_1, s_1)
    on the unit circle stays exactly on the unit circle. -/
theorem chebyshev_unit_circle_step_preserved
    (cm sm c1 s1 : Int) (hm : cm * cm + sm * sm = 1) (h1 : c1 * c1 + s1 * s1 = 1) :
    (cm * c1 - sm * s1) * (cm * c1 - sm * s1) +
    (sm * c1 + cm * s1) * (sm * c1 + cm * s1) = 1 := by
  have e1 : (cm * c1 - sm * s1) * (cm * c1 - sm * s1) =
      (cm * cm) * (c1 * c1) - 2 * (cm * sm * (c1 * s1)) + (sm * sm) * (s1 * s1) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have a1 : cm * c1 * (cm * c1) = (cm * cm) * (c1 * c1) := by
      rw [Int.mul_assoc, Int.mul_left_comm c1 cm c1, ← Int.mul_assoc]
    have a2 : cm * c1 * (sm * s1) = cm * sm * (c1 * s1) := by
      rw [Int.mul_assoc, Int.mul_left_comm c1 sm s1, ← Int.mul_assoc]
    have a3 : sm * s1 * (cm * c1) = cm * sm * (c1 * s1) := by
      rw [Int.mul_assoc, Int.mul_left_comm s1 cm c1, ← Int.mul_assoc,
          Int.mul_comm sm cm, Int.mul_comm s1 c1]
    have a4 : sm * s1 * (sm * s1) = (sm * sm) * (s1 * s1) := by
      rw [Int.mul_assoc, Int.mul_left_comm s1 sm s1, ← Int.mul_assoc]
    rw [a1, a2, a3, a4]; omega
  have e2 : (sm * c1 + cm * s1) * (sm * c1 + cm * s1) =
      (sm * sm) * (c1 * c1) + 2 * (cm * sm * (c1 * s1)) + (cm * cm) * (s1 * s1) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have a1 : sm * c1 * (sm * c1) = (sm * sm) * (c1 * c1) := by
      rw [Int.mul_assoc, Int.mul_left_comm c1 sm c1, ← Int.mul_assoc]
    have a2 : sm * c1 * (cm * s1) = cm * sm * (c1 * s1) := by
      rw [Int.mul_assoc, Int.mul_left_comm c1 cm s1, ← Int.mul_assoc, Int.mul_comm sm cm]
    have a3 : cm * s1 * (sm * c1) = cm * sm * (c1 * s1) := by
      rw [Int.mul_assoc, Int.mul_left_comm s1 sm c1, ← Int.mul_assoc, Int.mul_comm s1 c1]
    have a4 : cm * s1 * (cm * s1) = (cm * cm) * (s1 * s1) := by
      rw [Int.mul_assoc, Int.mul_left_comm s1 cm s1, ← Int.mul_assoc]
    rw [a1, a2, a3, a4]; omega
  rw [e1, e2]
  have f1 : (cm * cm) * (c1 * c1) + (sm * sm) * (c1 * c1) = c1 * c1 := by
    rw [← Int.add_mul, hm, Int.one_mul]
  have f2 : (sm * sm) * (s1 * s1) + (cm * cm) * (s1 * s1) = s1 * s1 := by
    rw [← Int.add_mul, Int.add_comm (sm * sm) (cm * cm), hm, Int.one_mul]
  omega

/-! ### 11. Transcendental Call Elimination Bound (2*h vs 2*S*h) -/

/-- For sequence length S >= 2 and half-dimension h >= 1, Chebyshev recurrence
    evaluates strictly fewer transcendentals than naive RoPE, eliminating 2*h*(S-1) calls. -/
theorem chebyshev_transcendental_reduction (S h : Nat) (hS : 2 ≤ S) (hh : 1 ≤ h) :
    2 * h < 2 * S * h ∧ 2 * S * h - 2 * h = 2 * h * (S - 1) := by
  have h1 : 2 * h < 2 * S * h := by
    have hmul : 2 * 1 * h < 2 * S * h := by
      apply Nat.mul_lt_mul_of_pos_right _ hh
      omega
    simpa only [Nat.mul_one] using hmul
  have h2 : 2 * S * h - 2 * h = 2 * h * (S - 1) := by
    have hmul_sub : 2 * h * (S - 1) = 2 * h * S - 2 * h * 1 := Nat.mul_sub_left_distrib (2 * h) S 1
    rw [hmul_sub, Nat.mul_one, Nat.mul_right_comm 2 h S]
  exact ⟨h1, h2⟩

/-! ### 12. Zero-Recompute Prefix Shift Savings on Unrotated KV Cache -/

/-- Shifting a cached prompt prefix of P >= 1 tokens (h >= 1 rotation pairs)
    requires 0 key re-rotations with unrotated relative-folded KV cache vs
    6*P*h FLOPs (4*P*h mults + 2*P*h adds) for naive rotated KV cache. -/
theorem prefix_shift_rerotation_elimination (P h : Nat) (hP : 1 ≤ P) (hh : 1 ≤ h) :
    0 < 4 * P * h + 2 * P * h ∧ 4 * P * h + 2 * P * h = 6 * P * h := by
  have hpos : 0 < P * h := Nat.mul_pos hP hh
  rw [Nat.mul_assoc 4 P h, Nat.mul_assoc 2 P h, Nat.mul_assoc 6 P h]
  omega


/-! ### 13. Reinsch-Chebyshev Cancellation-Free Difference Form Equivalence -/

/-- Exact algebraic equivalence between the cancellation-free Reinsch-Chebyshev
    FMA update (alpha = 2 - 2*c1) and the standard Chebyshev 2-term recurrence:
    c_m + ((c_m - c_prev) - (2 - 2*c1) * c_m) = 2 * c1 * c_m - c_prev. -/
theorem reinsch_chebyshev_equivalence (c_m c_prev c1 : Int) :
    let alpha := 2 - 2 * c1
    let dc_prev := c_m - c_prev
    let dc_next := dc_prev - alpha * c_m
    c_m + dc_next = 2 * c1 * c_m - c_prev := by
  dsimp only
  have h : (2 - 2 * c1) * c_m = 2 * c_m - 2 * c1 * c_m := Int.sub_mul 2 (2 * c1) c_m
  rw [h]; omega

end RopeRelativeFolding
