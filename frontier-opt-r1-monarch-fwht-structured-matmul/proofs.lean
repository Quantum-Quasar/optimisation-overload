/-
  Machine-Checked Lean 4 Proofs for Fast Walsh-Hadamard Transform (FWHT)
  and Monarch / Butterfly Block-Diagonal Matrix Factorization.

  Pure Lean 4 core (`Init` only — ZERO Mathlib, ZERO sorry, ZERO custom axioms).
-/

namespace MonarchFWHT

/-! ### 1. Exact Sylvester Hadamard Dense Matvec & Butterfly FWHT (N = 2, 4, 8) -/

/-- Dense Sylvester H_2 matrix-vector product over Int. -/
def hadamard2 (x0 x1 : Int) : Int × Int :=
  (x0 + x1, x0 - x1)

/-- 1-stage butterfly FWHT for N = 2. -/
def fwht2 (x0 x1 : Int) : Int × Int :=
  (x0 + x1, x0 - x1)

/-- Dense Sylvester H_4 = H_2 ⊗ H_2 matrix-vector product over Int. -/
def hadamard4 (x0 x1 x2 x3 : Int) : Int × Int × Int × Int :=
  ( x0 + x1 + x2 + x3
  , x0 - x1 + x2 - x3
  , x0 + x1 - x2 - x3
  , x0 - x1 - x2 + x3 )

/-- 2-stage iterative butterfly FWHT for N = 4 (zero multiplications, 8 add/subs). -/
def fwht4 (x0 x1 x2 x3 : Int) : Int × Int × Int × Int :=
  -- Stage 1 (stride 1)
  let a0 := x0 + x1
  let a1 := x0 - x1
  let a2 := x2 + x3
  let a3 := x2 - x3
  -- Stage 2 (stride 2)
  (a0 + a2, a1 + a3, a0 - a2, a1 - a3)

/-- Dense Sylvester H_8 = H_2 ⊗ H_4 matrix-vector product over Int. -/
def hadamard8 (x0 x1 x2 x3 x4 x5 x6 x7 : Int) :
    Int × Int × Int × Int × Int × Int × Int × Int :=
  ( x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7
  , x0 - x1 + x2 - x3 + x4 - x5 + x6 - x7
  , x0 + x1 - x2 - x3 + x4 + x5 - x6 - x7
  , x0 - x1 - x2 + x3 + x4 - x5 - x6 + x7
  , x0 + x1 + x2 + x3 - x4 - x5 - x6 - x7
  , x0 - x1 + x2 - x3 - x4 + x5 - x6 + x7
  , x0 + x1 - x2 - x3 - x4 - x5 + x6 + x7
  , x0 - x1 - x2 + x3 - x4 + x5 + x6 - x7 )

/-- 3-stage iterative butterfly FWHT for N = 8 (zero multiplications, 24 add/subs). -/
def fwht8 (x0 x1 x2 x3 x4 x5 x6 x7 : Int) :
    Int × Int × Int × Int × Int × Int × Int × Int :=
  -- Stage 1 (stride 1)
  let a0 := x0 + x1; let a1 := x0 - x1
  let a2 := x2 + x3; let a3 := x2 - x3
  let a4 := x4 + x5; let a5 := x4 - x5
  let a6 := x6 + x7; let a7 := x6 - x7
  -- Stage 2 (stride 2)
  let b0 := a0 + a2; let b1 := a1 + a3
  let b2 := a0 - a2; let b3 := a1 - a3
  let b4 := a4 + a6; let b5 := a5 + a7
  let b6 := a4 - a6; let b7 := a5 - a7
  -- Stage 3 (stride 4)
  (b0 + b4, b1 + b5, b2 + b6, b3 + b7,
   b0 - b4, b1 - b5, b2 - b6, b3 - b7)

/-- Theorem 1: Sylvester H_2 orthogonality (`H_2 * H_2^T = 2 * I_2`). -/
theorem hadamard2_orthogonality (x0 x1 : Int) :
    let (y0, y1) := hadamard2 x0 x1
    hadamard2 y0 y1 = (2 * x0, 2 * x1) := by
  simp only [hadamard2, Prod.mk.injEq]
  omega

/-- Theorem 2: Butterfly FWHT equals dense H_2 matvec for all vectors. -/
theorem fwht2_eq_dense_hadamard2 (x0 x1 : Int) :
    fwht2 x0 x1 = hadamard2 x0 x1 := rfl

/-- Theorem 3: Sylvester H_4 orthogonality (`H_4 * H_4^T = 4 * I_4`). -/
theorem hadamard4_orthogonality (x0 x1 x2 x3 : Int) :
    let (y0, y1, y2, y3) := hadamard4 x0 x1 x2 x3
    hadamard4 y0 y1 y2 y3 = (4 * x0, 4 * x1, 4 * x2, 4 * x3) := by
  simp only [hadamard4, Prod.mk.injEq]
  omega

/-- Theorem 4: 2-stage butterfly FWHT equals dense Sylvester H_4 matvec for all vectors. -/
theorem fwht4_eq_dense_hadamard4 (x0 x1 x2 x3 : Int) :
    fwht4 x0 x1 x2 x3 = hadamard4 x0 x1 x2 x3 := by
  simp only [fwht4, hadamard4, Prod.mk.injEq]
  omega

/-- Theorem 5: Sylvester H_8 orthogonality (`H_8 * H_8^T = 8 * I_8`). -/
theorem hadamard8_orthogonality (x0 x1 x2 x3 x4 x5 x6 x7 : Int) :
    let (y0, y1, y2, y3, y4, y5, y6, y7) := hadamard8 x0 x1 x2 x3 x4 x5 x6 x7
    hadamard8 y0 y1 y2 y3 y4 y5 y6 y7 =
      (8 * x0, 8 * x1, 8 * x2, 8 * x3, 8 * x4, 8 * x5, 8 * x6, 8 * x7) := by
  simp only [hadamard8, Prod.mk.injEq]
  omega

/-- Theorem 6: 3-stage butterfly FWHT equals dense Sylvester H_8 matvec for all vectors. -/
theorem fwht8_eq_dense_hadamard8 (x0 x1 x2 x3 x4 x5 x6 x7 : Int) :
    fwht8 x0 x1 x2 x3 x4 x5 x6 x7 = hadamard8 x0 x1 x2 x3 x4 x5 x6 x7 := by
  simp only [fwht8, hadamard8, Prod.mk.injEq]
  omega

/-! ### 2. Asymptotic & Exact FLOP Dominance Theorems -/

/-- Auxiliary lemma: `k < 2^k` for all `k : Nat`. -/
theorem lt_two_pow (k : Nat) : k < 2 ^ k := by
  induction k with
  | zero => decide
  | succ n ih =>
    have hpow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by
      rw [Nat.pow_succ, Nat.mul_two]
    rw [hpow]
    have h1 : 1 ≤ 2 ^ n := Nat.one_le_two_pow
    omega

/-- Theorem 7: FWHT FLOP dominance (`N * log2(N) < N^2` for all `N = 2^k`, `k ≥ 1`).
    Proves that `N * k` butterfly add/subs is strictly fewer than `N * N` dense MACs. -/
theorem fwht_flop_strict_dominance (k : Nat) :
    (2 ^ k) * k < (2 ^ k) * (2 ^ k) := by
  have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
  exact Nat.mul_lt_mul_of_pos_left (lt_two_pow k) hpos

/-- Theorem 8: Monarch FLOP dominance (`2 * N * sqrt(N) < N^2`).
    Writing `N = m^2` with `m ≥ 3` (`N ≥ 9`), Monarch `2 * m^3` MACs is strictly less than
    dense `N^2 = m^4` MACs. -/
theorem monarch_flop_strict_dominance (m : Nat) (hm : 3 ≤ m) :
    2 * (m * m * m) < (m * m) * (m * m) := by
  have hm_pos : 0 < m := by omega
  have hm3_pos : 0 < m * m * m := Nat.mul_pos (Nat.mul_pos hm_pos hm_pos) hm_pos
  have h2m : 2 < m := by omega
  have hmul : 2 * (m * m * m) < m * (m * m * m) :=
    Nat.mul_lt_mul_of_pos_right h2m hm3_pos
  have hassoc : m * (m * m * m) = (m * m) * (m * m) := by
    rw [Nat.mul_assoc, Nat.mul_assoc]
  rw [← hassoc]
  exact hmul

/-- Theorem 9: Exact Monarch compression ratio bound (`r`-fold reduction when `m ≥ 2 * r`).
    For `N = m^2` and `m ≥ 2 * r`, dense `N^2` is at least `r` times Monarch `2 N^{3/2}`. -/
theorem monarch_compression_ratio_bound (m r : Nat) (h : 2 * r ≤ m) :
    r * (2 * (m * m * m)) ≤ (m * m) * (m * m) := by
  have h1 : (2 * r) * (m * m * m) ≤ m * (m * m * m) :=
    Nat.mul_le_mul_right (m * m * m) h
  have hlhs : r * (2 * (m * m * m)) = (2 * r) * (m * m * m) := by
    rw [← Nat.mul_assoc, Nat.mul_comm r 2]
  have hrhs : m * (m * m * m) = (m * m) * (m * m) := by
    rw [Nat.mul_assoc, Nat.mul_assoc]
  rw [hlhs, ← hrhs]
  exact h1

/-- Theorem 10: Monarch block-transpose permutation `P` is an exact involution (`P^2 = I`).
    Transposing `(i, j) ↦ (j, i)` twice on an `m × m` reshaped grid returns `(i, j)`. -/
def monarchPerm (p : Nat × Nat) : Nat × Nat :=
  (p.2, p.1)

theorem monarch_perm_involution (i j : Nat) :
    monarchPerm (monarchPerm (i, j)) = (i, j) := rfl

end MonarchFWHT
