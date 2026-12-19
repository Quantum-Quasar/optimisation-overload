/-
  Machine-Checked Lean 4 Proofs for Schreiber-Van Loan Compact WY
  Blocked Householder QR (`Q = I - Y T Y^T`).

  Pure Lean 4 core (`Init` only — ZERO Mathlib, ZERO sorry, ZERO custom axioms).
-/

namespace CompactWYQR

/-! ### 1. Exact Scaled Householder Reflector Algebra over `Int` -/

/-- 2D dot product over Int. -/
def dot2 (x0 x1 y0 y1 : Int) : Int :=
  x0 * y0 + x1 * y1

/-- Scaled Householder reflector `H_s(x) = s * x - 2 * (v^T x) * v` where `s = v^T v`.
    Clearing the denominator `s` lets us prove exact orthogonality and involution over `Int`. -/
def householder2 (v0 v1 x0 x1 : Int) : Int × Int :=
  let s := dot2 v0 v1 v0 v1
  let d := dot2 v0 v1 x0 x1
  (s * x0 - 2 * d * v0, s * x1 - 2 * d * v1)

/-- Theorem 1: Householder reflector symmetry (`<x, H_s y> = <H_s x, y>`). -/
theorem householder_symmetry_2d (v0 v1 x0 x1 y0 y1 : Int) :
    let (hy0, hy1) := householder2 v0 v1 y0 y1
    let (hx0, hx1) := householder2 v0 v1 x0 x1
    dot2 x0 x1 hy0 hy1 = dot2 hx0 hx1 y0 y1 := by
  simp only [householder2, dot2]
  generalize hs : v0 * v0 + v1 * v1 = s
  simp only [Int.mul_sub, Int.sub_mul, Int.mul_add, Int.add_mul]
  have e1 : x0 * (s * y0) = s * x0 * y0 := by simp [Int.mul_comm, Int.mul_left_comm]
  have e2 : x1 * (s * y1) = s * x1 * y1 := by simp [Int.mul_comm, Int.mul_left_comm]
  have e3 : x0 * (2 * (v0 * y0) * v0) = 2 * (v0 * x0) * v0 * y0 := by simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  have e4 : x0 * (2 * (v1 * y1) * v0) = 2 * (v0 * x0) * v1 * y1 := by simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  have e5 : x1 * (2 * (v0 * y0) * v1) = 2 * (v1 * x1) * v0 * y0 := by simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  have e6 : x1 * (2 * (v1 * y1) * v1) = 2 * (v1 * x1) * v1 * y1 := by simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  rw [e1, e2, e3, e4, e5, e6]
  omega

/-- Theorem 2: Householder reflector involution (`H_s(H_s(x)) = s^2 * x`, i.e., `H^2 = I`). -/
theorem householder_involution_2d (v0 v1 x0 x1 : Int) :
    let s := dot2 v0 v1 v0 v1
    let (y0, y1) := householder2 v0 v1 x0 x1
    householder2 v0 v1 y0 y1 = (s * s * x0, s * s * x1) := by
  simp only [householder2, dot2, Prod.mk.injEq]
  have hd : v0 * ((v0 * v0 + v1 * v1) * x0 - 2 * (v0 * x0 + v1 * x1) * v0) +
      v1 * ((v0 * v0 + v1 * v1) * x1 - 2 * (v0 * x0 + v1 * x1) * v1) =
      -((v0 * v0 + v1 * v1) * (v0 * x0 + v1 * x1)) := by
    simp only [Int.mul_sub, Int.mul_add, Int.add_mul]
    have c1 : v0 * (v0 * v0 * x0) = v0 * x0 * v0 * v0 := by simp [Int.mul_comm, Int.mul_left_comm]
    have c2 : v0 * (v1 * v1 * x0) = v0 * x0 * v1 * v1 := by simp [Int.mul_comm, Int.mul_left_comm]
    have c3 : v0 * (2 * (v0 * x0) * v0) = 2 * (v0 * x0 * v0 * v0) := by simp [Int.mul_assoc, Int.mul_comm]
    have c4 : v0 * (2 * (v1 * x1) * v0) = 2 * (v1 * x1 * v0 * v0) := by simp [Int.mul_assoc, Int.mul_comm]
    have c5 : v1 * (v0 * v0 * x1) = v1 * x1 * v0 * v0 := by simp [Int.mul_comm, Int.mul_left_comm]
    have c6 : v1 * (v1 * v1 * x1) = v1 * x1 * v1 * v1 := by simp [Int.mul_comm, Int.mul_left_comm]
    have c7 : v1 * (2 * (v0 * x0) * v1) = 2 * (v0 * x0 * v1 * v1) := by simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
    have c8 : v1 * (2 * (v1 * x1) * v1) = 2 * (v1 * x1 * v1 * v1) := by simp [Int.mul_assoc, Int.mul_comm]
    have r1 : v0 * v0 * (v0 * x0) = v0 * x0 * v0 * v0 := by simp [Int.mul_comm, Int.mul_left_comm]
    have r2 : v0 * v0 * (v1 * x1) = v1 * x1 * v0 * v0 := by simp [Int.mul_comm, Int.mul_left_comm]
    have r3 : v1 * v1 * (v0 * x0) = v0 * x0 * v1 * v1 := by simp [Int.mul_comm, Int.mul_left_comm]
    have r4 : v1 * v1 * (v1 * x1) = v1 * x1 * v1 * v1 := by simp [Int.mul_comm, Int.mul_left_comm]
    rw [c1, c2, c3, c4, c5, c6, c7, c8, r1, r2, r3, r4]
    omega
  rw [hd]
  constructor
  · simp only [Int.mul_sub, Int.mul_neg, Int.neg_mul, Int.sub_neg, Int.mul_assoc]
    have h1 : (v0 * v0 + v1 * v1) * (2 * ((v0 * x0 + v1 * x1) * v0)) =
        2 * ((v0 * v0 + v1 * v1) * ((v0 * x0 + v1 * x1) * v0)) := by
      simp [Int.mul_left_comm]
    rw [h1]
    omega
  · simp only [Int.mul_sub, Int.mul_neg, Int.neg_mul, Int.sub_neg, Int.mul_assoc]
    have h1 : (v0 * v0 + v1 * v1) * (2 * ((v0 * x0 + v1 * x1) * v1)) =
        2 * ((v0 * v0 + v1 * v1) * ((v0 * x0 + v1 * x1) * v1)) := by
      simp [Int.mul_left_comm]
    rw [h1]
    omega

/-- Theorem 3: Householder reflector fixes vectors orthogonal to `v` (`v^T x = 0 → H_s(x) = s * x`). -/
theorem householder_fixes_orthogonal_2d (v0 v1 x0 x1 : Int) (h : dot2 v0 v1 x0 x1 = 0) :
    let s := dot2 v0 v1 v0 v1
    householder2 v0 v1 x0 x1 = (s * x0, s * x1) := by
  simp [householder2, h]

/-- Theorem 4: Householder reflector negates the normal vector `v` (`H_s(v) = - s * v`). -/
theorem householder_negates_normal_2d (v0 v1 : Int) :
    let s := dot2 v0 v1 v0 v1
    householder2 v0 v1 v0 v1 = (-(s * v0), -(s * v1)) := by
  simp only [householder2, Prod.mk.injEq]
  constructor
  · rw [Int.mul_assoc 2]
    omega
  · rw [Int.mul_assoc 2]
    omega

/-! ### 2. Schreiber-Van Loan Compact WY Representation (`H1 * H2 = I - Y T Y^T`) -/

/-- Exact coefficient vector `(c_x, c_v1, c_v2)` representing `c_x * x + c_v1 * v1 + c_v2 * v2`
    when applying sequential reflectors `H1 (H2 x)` with `H_i = I - tau_i v_i v_i^T`,
    given inner products `a1 = v1^T x`, `a2 = v2^T x`, `c = v1^T v2`. -/
def sequentialTwoReflectors (tau1 tau2 a1 a2 c : Int) : Int × Int × Int :=
  (1, -(tau1 * (a1 - tau2 * a2 * c)), -(tau2 * a2))

/-- Upper-triangular 2x2 Schreiber-Van Loan matrix `T = [[tau1, -tau1 * tau2 * c], [0, tau2]]`. -/
def compactWY_T (tau1 tau2 c : Int) : (Int × Int) × (Int × Int) :=
  ((tau1, -(tau1 * tau2 * c)), (0, tau2))

/-- Apply `I - Y T Y^T` to `x` using `Y^T x = (a1, a2)`. Returns `(c_x, c_v1, c_v2)`. -/
def applyCompactWY (tau1 tau2 a1 a2 c : Int) : Int × Int × Int :=
  let ((t11, t12), (t21, t22)) := compactWY_T tau1 tau2 c
  let w1 := t11 * a1 + t12 * a2
  let w2 := t21 * a1 + t22 * a2
  (1, -w1, -w2)

/-- Apply `(I - Y T Y^T)^T = I - Y T^T Y^T` to `x` (the exact trailing-matrix update `A - Y (T^T (Y^T A))`). -/
def applyCompactWYTranspose (tau1 tau2 a1 a2 c : Int) : Int × Int × Int :=
  let ((t11, t12), (t21, t22)) := compactWY_T tau1 tau2 c
  let w1 := t11 * a1 + t21 * a2
  let w2 := t12 * a1 + t22 * a2
  (1, -w1, -w2)

/-- Sequential reversed reflectors `H2 (H1 x)` (the exact transpose of `H1 H2`). -/
def sequentialTwoReflectorsRev (tau1 tau2 a1 a2 c : Int) : Int × Int × Int :=
  (1, -(tau1 * a1), -(tau2 * (a2 - tau1 * a1 * c)))

/-- Theorem 5: Exact Schreiber-Van Loan Compact WY identity (`H1 * H2 = I - Y T Y^T`). -/
theorem compact_wy_equals_two_reflectors (tau1 tau2 a1 a2 c : Int) :
    applyCompactWY tau1 tau2 a1 a2 c = sequentialTwoReflectors tau1 tau2 a1 a2 c := by
  simp only [applyCompactWY, sequentialTwoReflectors, compactWY_T, Prod.mk.injEq]
  refine ⟨trivial, ?_, ?_⟩
  · simp only [Int.mul_sub, Int.neg_mul]
    have h : tau1 * tau2 * c * a2 = tau1 * (tau2 * a2 * c) := by
      simp [Int.mul_comm, Int.mul_left_comm]
    rw [h]
    omega
  · simp

/-- Theorem 6: `T` in Schreiber-Van Loan Compact WY is strictly upper-triangular (`T_{21} = 0`). -/
theorem compact_wy_T_upper_triangular (tau1 tau2 c : Int) :
    (compactWY_T tau1 tau2 c).2.1 = 0 := rfl

/-- Theorem 7: Exact trailing-matrix transpose identity (`H2 * H1 = I - Y T^T Y^T`),
    proving that `A ← A - Y (T^T (Y^T A))` equals sequential application of `H1` then `H2`. -/
theorem compact_wy_transpose_equals_reversed_reflectors (tau1 tau2 a1 a2 c : Int) :
    applyCompactWYTranspose tau1 tau2 a1 a2 c = sequentialTwoReflectorsRev tau1 tau2 a1 a2 c := by
  simp only [applyCompactWYTranspose, sequentialTwoReflectorsRev, compactWY_T, Prod.mk.injEq]
  refine ⟨trivial, ?_, ?_⟩
  · simp
  · simp only [Int.mul_sub, Int.neg_mul]
    have h : tau1 * tau2 * c * a1 = tau2 * (tau1 * a1 * c) := by
      simp [Int.mul_comm, Int.mul_left_comm]
    rw [h]
    omega

/-! ### 3. BLAS-3 Memory Traffic, Arithmetic Intensity & Compact Storage Dominance -/

/-- Unblocked BLAS-2 trailing-matrix traffic over `b` steps: reads & writes `m * n` elements `b` times. -/
def blas2TrailingTraffic (m n b : Nat) : Nat :=
  2 * b * m * n

/-- Compact WY BLAS-3 trailing-matrix traffic: 1 read for `Y^T A` + 1 read & 1 write for `A - Y Z`. -/
def blas3TrailingTraffic (m n : Nat) : Nat :=
  3 * m * n

/-- Theorem 8: Strict BLAS-3 memory-traffic reduction over BLAS-2 for every block size `b ≥ 2`. -/
theorem blas3_strict_memory_traffic_reduction (m n b : Nat) (hm : 0 < m) (hn : 0 < n) (hb : 2 ≤ b) :
    blas3TrailingTraffic m n < blas2TrailingTraffic m n b := by
  unfold blas3TrailingTraffic blas2TrailingTraffic
  have hmn : 0 < m * n := Nat.mul_pos hm hn
  have h3 : 3 < 2 * b := by omega
  have hlhs : 3 * m * n = 3 * (m * n) := Nat.mul_assoc 3 m n
  have hrhs : 2 * b * m * n = (2 * b) * (m * n) := by
    rw [Nat.mul_assoc (2 * b) m n]
  rw [hlhs, hrhs]
  exact Nat.mul_lt_mul_of_pos_right h3 hmn

/-- Theorem 9: Compact WY BLAS-3 arithmetic intensity strictly exceeds BLAS-2 intensity (`2` FLOPs/elem)
    for all `b ≥ 2`. Cleared of denominators: `2 * (3 * m * n) < 4 * b * m * n`. -/
theorem blas3_arithmetic_intensity_boost (m n b : Nat) (hm : 0 < m) (hn : 0 < n) (hb : 2 ≤ b) :
    2 * blas3TrailingTraffic m n < 4 * b * m * n := by
  unfold blas3TrailingTraffic
  have hmn : 0 < m * n := Nat.mul_pos hm hn
  have h6 : 6 < 4 * b := by omega
  have hlhs : 2 * (3 * m * n) = 6 * (m * n) := by
    rw [Nat.mul_assoc 3 m n, ← Nat.mul_assoc 2 3 (m * n)]
  have hrhs : 4 * b * m * n = (4 * b) * (m * n) := Nat.mul_assoc (4 * b) m n
  rw [hlhs, hrhs]
  exact Nat.mul_lt_mul_of_pos_right h6 hmn

/-- Theorem 10: Schreiber-Van Loan Compact WY storage (`m*b + b*b`) strictly improves over
    original Bischof-Van Loan WY (`2*m*b`) for all `b < m` (`b > 0`). -/
theorem compact_wy_storage_beats_original_wy (m b : Nat) (hb_pos : 0 < b) (hbm : b < m) :
    m * b + b * b < 2 * m * b := by
  have h1 : b * b < m * b := Nat.mul_lt_mul_of_pos_right hbm hb_pos
  have h2 : 2 * m * b = m * b + m * b := by
    rw [Nat.two_mul, Nat.add_mul]
  rw [h2]
  exact Nat.add_lt_add_left h1 (m * b)

end CompactWYQR
