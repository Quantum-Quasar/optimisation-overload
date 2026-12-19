/-
  Sherman-Morrison-Woodbury Low-Rank Inverse Update
  Pure Lean 4 Core (`Init` only) — ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.

  Formalizes:
  1. Full non-commutative matrix-ring Woodbury right-inverse and left-inverse identities:
       (A + U C V) (A^{-1} - A^{-1} U (C^{-1} + V A^{-1} U)^{-1} V A^{-1}) = I
       (A^{-1} - A^{-1} U (C^{-1} + V A^{-1} U)^{-1} V A^{-1}) (A + U C V) = I
  2. Sherman-Morrison rank-1 specialization (C = I) & uniqueness of inverse
  3. Zero-perturbation recovery & exact cleared-denominator scalar identity over Int
  4. Asymptotic & concrete FLOP dominance: N^2 k + k^3 < N^3, N^2 + 1 < N^3,
     and exact Woodbury vs full LU-inversion FLOP ratio bounds.
-/

namespace WoodburyInv

/-- Abstract associative ring with identity (models arbitrary N x N matrices over any field).
    All laws are fields of the structure — ZERO custom `axiom` declarations. -/
structure MatRing (R : Type) where
  zero : R
  one  : R
  add  : R → R → R
  neg  : R → R
  mul  : R → R → R
  add_assoc  : ∀ x y z, add (add x y) z = add x (add y z)
  add_comm   : ∀ x y, add x y = add y x
  add_zero   : ∀ x, add x zero = x
  add_neg    : ∀ x, add x (neg x) = zero
  mul_assoc  : ∀ x y z, mul (mul x y) z = mul x (mul y z)
  one_mul    : ∀ x, mul one x = x
  mul_one    : ∀ x, mul x one = x
  left_distrib  : ∀ x y z, mul x (add y z) = add (mul x y) (mul x z)
  right_distrib : ∀ x y z, mul (add x y) z = add (mul x z) (mul y z)

namespace MatRing

variable {R : Type} (M : MatRing R)

def sub (x y : R) : R := M.add x (M.neg y)

theorem zero_add (x : R) : M.add M.zero x = x := by
  rw [M.add_comm, M.add_zero]

theorem neg_add (x : R) : M.add (M.neg x) x = M.zero := by
  rw [M.add_comm, M.add_neg]

theorem mul_zero (x : R) : M.mul x M.zero = M.zero := by
  have h : M.add (M.mul x M.zero) (M.mul x M.zero) = M.mul x M.zero := by
    rw [← M.left_distrib, M.add_zero]
  have h2 := congrArg (fun t => M.add t (M.neg (M.mul x M.zero))) h
  rw [M.add_assoc, M.add_neg, M.add_zero] at h2
  exact h2

theorem zero_mul (x : R) : M.mul M.zero x = M.zero := by
  have h : M.add (M.mul M.zero x) (M.mul M.zero x) = M.mul M.zero x := by
    rw [← M.right_distrib, M.add_zero]
  have h2 := congrArg (fun t => M.add t (M.neg (M.mul M.zero x))) h
  rw [M.add_assoc, M.add_neg, M.add_zero] at h2
  exact h2

theorem mul_neg (x y : R) : M.mul x (M.neg y) = M.neg (M.mul x y) := by
  have h : M.add (M.mul x y) (M.mul x (M.neg y)) = M.zero := by
    rw [← M.left_distrib, M.add_neg, M.mul_zero]
  have h2 := congrArg (fun t => M.add (M.neg (M.mul x y)) t) h
  rw [← M.add_assoc, M.neg_add, M.zero_add, M.add_zero] at h2
  exact h2

theorem neg_mul (x y : R) : M.mul (M.neg x) y = M.neg (M.mul x y) := by
  have h : M.add (M.mul x y) (M.mul (M.neg x) y) = M.zero := by
    rw [← M.right_distrib, M.add_neg, M.zero_mul]
  have h2 := congrArg (fun t => M.add (M.neg (M.mul x y)) t) h
  rw [← M.add_assoc, M.neg_add, M.zero_add, M.add_zero] at h2
  exact h2

theorem sub_self (x : R) : M.sub x x = M.zero := M.add_neg x

theorem add_sub_cancel_right (x y : R) : M.add (M.sub x y) y = x := by
  unfold sub
  rw [M.add_assoc, M.neg_add, M.add_zero]

/-- Woodbury inverse formula in an abstract matrix ring. -/
def woodburyW (Ainv U Kinv V : R) : R :=
  M.sub Ainv (M.mul (M.mul (M.mul (M.mul Ainv U) Kinv) V) Ainv)

-- ============================================================================
-- Theorems 1–5: Non-Commutative Matrix Woodbury & Sherman-Morrison Identities
-- ============================================================================

/-- Theorem 1 (Exact Non-Commutative Woodbury Right-Inverse Identity):
    For any `A, U, C, V` with `A * Ainv = I`, `C * Cinv = I`, and
    `(Cinv + V * Ainv * U) * Kinv = I`, we have:
      `(A + U * C * V) * (Ainv - Ainv * U * Kinv * V * Ainv) = I`. -/
theorem woodbury_right_inverse
    (A Ainv U C Cinv V Kinv : R)
    (hAA : M.mul A Ainv = M.one)
    (hCC : M.mul C Cinv = M.one)
    (hKK : M.mul (M.add Cinv (M.mul (M.mul V Ainv) U)) Kinv = M.one) :
    M.mul (M.add A (M.mul (M.mul U C) V)) (M.woodburyW Ainv U Kinv V) = M.one := by
  unfold woodburyW sub
  rw [M.right_distrib, M.left_distrib, M.left_distrib]
  -- Simplify A * Ainv = I
  rw [hAA]
  -- Simplify A * (-(Ainv * U * Kinv * V * Ainv)) = -(U * Kinv * V * Ainv)
  have hTerm2 :
      M.mul A (M.neg (M.mul (M.mul (M.mul (M.mul Ainv U) Kinv) V) Ainv)) =
        M.neg (M.mul (M.mul (M.mul U Kinv) V) Ainv) := by
    rw [M.mul_neg]
    congr 1
    rw [← M.mul_assoc, ← M.mul_assoc, ← M.mul_assoc, ← M.mul_assoc, hAA, M.one_mul]
  rw [hTerm2]
  -- Rewrite U * Kinv * V * Ainv = U * C * Cinv * Kinv * V * Ainv
  have hInsertC :
      M.mul (M.mul (M.mul U Kinv) V) Ainv =
        M.mul (M.mul (M.mul (M.mul (M.mul U C) Cinv) Kinv) V) Ainv := by
    have hc : M.mul (M.mul U C) Cinv = U := by
      rw [M.mul_assoc U C Cinv, hCC, M.mul_one]
    rw [hc]
  -- Simplify (U * C * V) * (-(Ainv * U * Kinv * V * Ainv))
  have hTerm4 :
      M.mul (M.mul (M.mul U C) V) (M.neg (M.mul (M.mul (M.mul (M.mul Ainv U) Kinv) V) Ainv)) =
        M.neg (M.mul (M.mul (M.mul (M.mul (M.mul U C) (M.mul (M.mul V Ainv) U)) Kinv) V) Ainv) := by
    rw [M.mul_neg]
    congr 1
    simp only [M.mul_assoc]
  rw [hTerm4]
  -- Combine the two negative terms using K * Kinv = I
  have hSumNeg :
      M.add (M.neg (M.mul (M.mul (M.mul U Kinv) V) Ainv))
            (M.neg (M.mul (M.mul (M.mul (M.mul (M.mul U C) (M.mul (M.mul V Ainv) U)) Kinv) V) Ainv)) =
        M.neg (M.mul (M.mul (M.mul U C) V) Ainv) := by
    -- Show both negatives add up to -(U * C * (K * Kinv) * V * Ainv)
    have hPos :
        M.add (M.mul (M.mul (M.mul U Kinv) V) Ainv)
              (M.mul (M.mul (M.mul (M.mul (M.mul U C) (M.mul (M.mul V Ainv) U)) Kinv) V) Ainv) =
          M.mul (M.mul (M.mul U C) V) Ainv := by
      rw [hInsertC]
      rw [← M.right_distrib _ _ Ainv, ← M.right_distrib _ _ V, ← M.right_distrib _ _ Kinv]
      rw [← M.left_distrib (M.mul U C) Cinv (M.mul (M.mul V Ainv) U)]
      rw [M.mul_assoc (M.mul U C) (M.add Cinv (M.mul (M.mul V Ainv) U)) Kinv, hKK, M.mul_one]
    -- Use -(x + y) = -x + -y via uniqueness of additive inverse
    have hNegAdd : ∀ x y : R, M.add (M.neg x) (M.neg y) = M.neg (M.add x y) := by
      intro x y
      have hz : M.add (M.add x y) (M.add (M.neg x) (M.neg y)) = M.zero := by
        rw [M.add_assoc x y, ← M.add_assoc y (M.neg x), M.add_comm y (M.neg x),
            M.add_assoc (M.neg x) y (M.neg y), M.add_neg, M.add_zero, M.add_neg]
      have hz2 := congrArg (fun t => M.add (M.neg (M.add x y)) t) hz
      rw [← M.add_assoc, M.neg_add, M.zero_add, M.add_zero] at hz2
      exact hz2
    rw [hNegAdd, hPos]
  -- Now cancel (U * C * V * Ainv) against -(U * C * V * Ainv)
  rw [M.add_assoc M.one,
      M.add_comm (M.mul (M.mul (M.mul U C) V) Ainv),
      ← M.add_assoc (M.neg (M.mul (M.mul (M.mul U Kinv) V) Ainv)),
      hSumNeg,
      M.neg_add,
      M.add_zero]

/-- Theorem 2 (Exact Non-Commutative Woodbury Left-Inverse Identity):
    For any `A, U, C, V` with `Ainv * A = I`, `Cinv * C = I`, and
    `Kinv * (Cinv + V * Ainv * U) = I`, we have:
      `(Ainv - Ainv * U * Kinv * V * Ainv) * (A + U * C * V) = I`. -/
theorem woodbury_left_inverse
    (A Ainv U C Cinv V Kinv : R)
    (hAA : M.mul Ainv A = M.one)
    (hCC : M.mul Cinv C = M.one)
    (hKK : M.mul Kinv (M.add Cinv (M.mul (M.mul V Ainv) U)) = M.one) :
    M.mul (M.woodburyW Ainv U Kinv V) (M.add A (M.mul (M.mul U C) V)) = M.one := by
  unfold woodburyW sub
  rw [M.left_distrib, M.right_distrib, M.right_distrib]
  rw [hAA]
  have hTerm2 :
      M.mul (M.neg (M.mul (M.mul (M.mul (M.mul Ainv U) Kinv) V) Ainv)) A =
        M.neg (M.mul (M.mul (M.mul Ainv U) Kinv) V) := by
    rw [M.neg_mul]
    congr 1
    rw [M.mul_assoc (M.mul (M.mul (M.mul Ainv U) Kinv) V) Ainv A, hAA, M.mul_one]
  rw [hTerm2]
  have hInsertC :
      M.mul (M.mul (M.mul Ainv U) Kinv) V =
        M.mul (M.mul (M.mul (M.mul (M.mul Ainv U) Kinv) Cinv) C) V := by
    have hc : M.mul (M.mul (M.mul (M.mul Ainv U) Kinv) Cinv) C = M.mul (M.mul Ainv U) Kinv := by
      rw [M.mul_assoc (M.mul (M.mul Ainv U) Kinv) Cinv C, hCC, M.mul_one]
    rw [hc]
  have hTerm4 :
      M.mul (M.neg (M.mul (M.mul (M.mul (M.mul Ainv U) Kinv) V) Ainv)) (M.mul (M.mul U C) V) =
        M.neg (M.mul (M.mul (M.mul (M.mul (M.mul Ainv U) Kinv) (M.mul (M.mul V Ainv) U)) C) V) := by
    rw [M.neg_mul]
    congr 1
    simp only [M.mul_assoc]
  rw [hTerm4]
  have hSumNeg :
      M.add (M.neg (M.mul (M.mul (M.mul Ainv U) Kinv) V))
            (M.neg (M.mul (M.mul (M.mul (M.mul (M.mul Ainv U) Kinv) (M.mul (M.mul V Ainv) U)) C) V)) =
        M.neg (M.mul Ainv (M.mul (M.mul U C) V)) := by
    have hPos :
        M.add (M.mul (M.mul (M.mul Ainv U) Kinv) V)
              (M.mul (M.mul (M.mul (M.mul (M.mul Ainv U) Kinv) (M.mul (M.mul V Ainv) U)) C) V) =
          M.mul Ainv (M.mul (M.mul U C) V) := by
      rw [hInsertC]
      rw [← M.right_distrib _ _ V, ← M.right_distrib _ _ C]
      rw [← M.left_distrib (M.mul (M.mul Ainv U) Kinv) Cinv (M.mul (M.mul V Ainv) U)]
      rw [M.mul_assoc (M.mul Ainv U) Kinv (M.add Cinv (M.mul (M.mul V Ainv) U)), hKK, M.mul_one]
      simp only [M.mul_assoc]
    have hNegAdd : ∀ x y : R, M.add (M.neg x) (M.neg y) = M.neg (M.add x y) := by
      intro x y
      have hz : M.add (M.add x y) (M.add (M.neg x) (M.neg y)) = M.zero := by
        rw [M.add_assoc x y, ← M.add_assoc y (M.neg x), M.add_comm y (M.neg x),
            M.add_assoc (M.neg x) y (M.neg y), M.add_neg, M.add_zero, M.add_neg]
      have hz2 := congrArg (fun t => M.add (M.neg (M.add x y)) t) hz
      rw [← M.add_assoc, M.neg_add, M.zero_add, M.add_zero] at hz2
      exact hz2
    rw [hNegAdd, hPos]
  rw [M.add_assoc M.one,
      M.add_comm (M.mul Ainv (M.mul (M.mul U C) V)),
      ← M.add_assoc (M.neg (M.mul (M.mul (M.mul Ainv U) Kinv) V)),
      hSumNeg,
      M.neg_add,
      M.add_zero]

/-- Theorem 3 (Sherman-Morrison Right-Inverse Specialization at C = I):
    `(A + U * V) * (Ainv - Ainv * U * (I + V * Ainv * U)^{-1} * V * Ainv) = I`. -/
theorem sherman_morrison_right_inverse
    (A Ainv U V Kinv : R)
    (hAA : M.mul A Ainv = M.one)
    (hKK : M.mul (M.add M.one (M.mul (M.mul V Ainv) U)) Kinv = M.one) :
    M.mul (M.add A (M.mul U V)) (M.woodburyW Ainv U Kinv V) = M.one := by
  have h := M.woodbury_right_inverse A Ainv U M.one M.one V Kinv hAA (M.one_mul M.one) hKK
  rw [M.mul_one] at h
  exact h

/-- Theorem 4 (Sherman-Morrison Left-Inverse Specialization at C = I):
    `(Ainv - Ainv * U * (I + V * Ainv * U)^{-1} * V * Ainv) * (A + U * V) = I`. -/
theorem sherman_morrison_left_inverse
    (A Ainv U V Kinv : R)
    (hAA : M.mul Ainv A = M.one)
    (hKK : M.mul Kinv (M.add M.one (M.mul (M.mul V Ainv) U)) = M.one) :
    M.mul (M.woodburyW Ainv U Kinv V) (M.add A (M.mul U V)) = M.one := by
  have h := M.woodbury_left_inverse A Ainv U M.one M.one V Kinv hAA (M.one_mul M.one) hKK
  rw [M.mul_one] at h
  exact h

/-- Theorem 5 (Uniqueness of the Woodbury Inverse):
    Any left inverse `B` of `A + U * C * V` equals the Woodbury formula `W`. -/
theorem woodbury_inverse_uniqueness
    (A Ainv U C Cinv V Kinv B : R)
    (hAA : M.mul A Ainv = M.one)
    (hCC : M.mul C Cinv = M.one)
    (hKK : M.mul (M.add Cinv (M.mul (M.mul V Ainv) U)) Kinv = M.one)
    (hB  : M.mul B (M.add A (M.mul (M.mul U C) V)) = M.one) :
    B = M.woodburyW Ainv U Kinv V := by
  have hR := M.woodbury_right_inverse A Ainv U C Cinv V Kinv hAA hCC hKK
  calc B = M.mul B M.one := (M.mul_one B).symm
       _ = M.mul B (M.mul (M.add A (M.mul (M.mul U C) V)) (M.woodburyW Ainv U Kinv V)) := by rw [hR]
       _ = M.mul (M.mul B (M.add A (M.mul (M.mul U C) V))) (M.woodburyW Ainv U Kinv V) := (M.mul_assoc _ _ _).symm
       _ = M.mul M.one (M.woodburyW Ainv U Kinv V) := by rw [hB]
       _ = M.woodburyW Ainv U Kinv V := M.one_mul _

/-- Theorem 6 (Zero-Perturbation Recovery):
    When `U = 0`, the Woodbury formula reduces identically to `Ainv`. -/
theorem woodbury_zero_update_recovers_Ainv (Ainv Kinv V : R) :
    M.woodburyW Ainv M.zero Kinv V = Ainv := by
  unfold woodburyW sub
  rw [M.mul_zero, M.zero_mul, M.zero_mul, M.zero_mul]
  have hNegZero : M.neg M.zero = M.zero := by
    have h := M.add_neg M.zero
    rw [M.zero_add] at h
    exact h
  rw [hNegZero, M.add_zero]

end MatRing

-- ============================================================================
-- Theorem 7: Cleared-Denominator Scalar Woodbury Identity Over Int
-- ============================================================================

/-- Theorem 7 (Exact Cleared-Denominator Scalar Woodbury Identity):
    For scalar `a, u, c, v : Int`, clearing denominators `a * (1 + v * a^{-1} * u * c) = a + u * c * v`
    gives `(a + u*c*v) * ((a + u*c*v) - u*c*v) = a * (a + u*c*v)`. -/
theorem scalar_woodbury_cleared_denom (a u c v : Int) :
    (a + u * c * v) * ((a + u * c * v) - u * c * v) = a * (a + u * c * v) := by
  have h : (a + u * c * v) - u * c * v = a := by omega
  rw [h, Int.mul_comm]

-- ============================================================================
-- Theorems 8–11: Complexity & FLOP Dominance (N^2 k + k^3 < N^3)
-- ============================================================================

def fullInvFlops (N : Nat) : Nat := 2 * N * N * N
def woodburyFlops (N k : Nat) : Nat := 6 * N * N * k + 4 * N * k * k + 2 * k * k * k

/-- Theorem 8 (Asymptotic Complexity Dominance `N^2 * k + k^3 < N^3`):
    Whenever `0 < k` and `2 * k <= N` (rank at most half the dimension),
    `N^2 * k + k^3 < N^3`. -/
theorem woodbury_complexity_dominance (N k : Nat) (hk : 0 < k) (hBound : 2 * k <= N) :
    N * N * k + k * k * k < N * N * N := by
  have hNpos : 0 < N := by omega
  have hKltN : k < N := by omega
  have hK2 : k * k < N * N := by
    have h1 : k * k < N * k := Nat.mul_lt_mul_of_pos_right hKltN hk
    have h2 : N * k < N * N := Nat.mul_lt_mul_of_pos_left hKltN hNpos
    exact Nat.lt_trans h1 h2
  have hK3 : k * k * k < N * N * k := Nat.mul_lt_mul_of_pos_right hK2 hk
  have h2k : N * N * (2 * k) <= N * N * N := Nat.mul_le_mul_left (N * N) hBound
  have hSplit : N * N * (2 * k) = N * N * k + N * N * k := by
    rw [Nat.mul_comm 2 k, ← Nat.mul_assoc, Nat.mul_two]
  omega

/-- Theorem 9 (Rank-1 Sherman-Morrison Strict Dominance `N^2 + 1 < N^3`):
    For every dimension `N >= 2`, rank-1 update cost `N^2 + 1` is strictly less than `N^3`. -/
theorem sherman_morrison_rank1_dominance (N : Nat) (hN : 2 <= N) :
    N * N + 1 < N * N * N := by
  have h := woodbury_complexity_dominance N 1 (by decide) (by omega)
  simpa using h

/-- Theorem 10 (Exact Concrete FLOP Dominance: Woodbury < Full LU Inversion):
    Whenever `0 < k` and `6 * k <= N` (e.g., `N >= 64` and `k <= 10`, or `N >= 128` and `k <= 16`),
    exact Woodbury FLOPs `6*N^2*k + 4*N*k^2 + 2*k^3` are strictly less than full LU inversion `2*N^3`. -/
theorem woodbury_exact_flop_dominance (N k : Nat) (hk : 0 < k) (hRatio : 6 * k <= N) :
    woodburyFlops N k < fullInvFlops N := by
  unfold woodburyFlops fullInvFlops
  have hNpos : 0 < N := by omega
  have hKlt : 4 * k < N := by omega
  have h4Nk2 : 4 * N * k * k < N * N * k := by
    have h1 : 4 * k * N < N * N := Nat.mul_lt_mul_of_pos_right hKlt hNpos
    have h2 : 4 * N * k = 4 * k * N := by
      rw [Nat.mul_assoc 4 N k, Nat.mul_comm N k, ← Nat.mul_assoc 4 k N]
    rw [h2]
    exact Nat.mul_lt_mul_of_pos_right h1 hk
  have h2k3 : 2 * k * k * k < N * N * k := by
    have h1 : 2 * k < N := by omega
    have h2 : k < N := by omega
    have h3 : (2 * k) * k < N * N := by
      have a : (2 * k) * k < N * k := Nat.mul_lt_mul_of_pos_right h1 hk
      have b : N * k < N * N := Nat.mul_lt_mul_of_pos_left h2 hNpos
      exact Nat.lt_trans a b
    have h4 : 2 * k * k * k = ((2 * k) * k) * k := rfl
    rw [h4]
    exact Nat.mul_lt_mul_of_pos_right h3 hk
  have h6 : 6 * N * N * k <= N * N * N := by
    have h1 : N * N * (6 * k) <= N * N * N := Nat.mul_le_mul_left (N * N) hRatio
    have h2 : 6 * N * N * k = N * N * (6 * k) := by
      rw [Nat.mul_assoc 6 N N, Nat.mul_assoc 6 (N * N) k, Nat.mul_comm (N * N) k,
          ← Nat.mul_assoc 6 k (N * N), Nat.mul_comm (6 * k) (N * N)]
    rw [h2]
    exact h1
  have hFull : 2 * N * N * N = N * N * N + N * N * N := by
    have a : 2 * N * N * N = 2 * (N * N * N) := by simp only [Nat.mul_assoc]
    rw [a, Nat.two_mul]
  have hBound2 : N * N * k + N * N * k <= N * N * N := by
    have h2k : 2 * k <= N := by omega
    have h1 : N * N * (2 * k) <= N * N * N := Nat.mul_le_mul_left (N * N) h2k
    have h2 : N * N * (2 * k) = N * N * k + N * N * k := by
      rw [Nat.mul_comm 2 k, ← Nat.mul_assoc, Nat.mul_two]
    omega
  omega

/-- Theorem 11 (Arbitrary s-Fold FLOP Speedup Guarantee for Rank-1 Updates):
    For any speedup target `s >= 1`, whenever `4 * s < N` and `N >= 4`,
    rank-1 Woodbury achieves strictly better than an `s`-fold FLOP reduction over full inversion:
      `s * woodburyFlops N 1 < fullInvFlops N`. -/
theorem woodbury_rank1_speedup_bound (N s : Nat) (hN : 4 <= N) (hs : 0 < s) (hDim : 4 * s < N) :
    s * woodburyFlops N 1 < fullInvFlops N := by
  unfold woodburyFlops fullInvFlops
  have hNpos : 0 < N := by omega
  have hW : 6 * N * N * 1 + 4 * N * 1 * 1 + 2 * 1 * 1 * 1 < 8 * (N * N) := by
    have a1 : 6 * N * N * 1 = 6 * (N * N) := by simp only [Nat.mul_one, Nat.mul_assoc]
    have a2 : 4 * N * 1 * 1 = 4 * N := by simp only [Nat.mul_one]
    have a3 : 2 * 1 * 1 * 1 = 2 := by decide
    have hSq : 4 * N + 2 < 2 * (N * N) := by
      have h4N : 4 * N <= N * N := Nat.mul_le_mul_right N hN
      have hSqGe : 16 <= N * N := by
        have h1 : 4 * 4 <= N * N := Nat.mul_le_mul hN hN
        exact h1
      omega
    rw [a1, a2, a3]
    omega
  have hS : s * (6 * N * N * 1 + 4 * N * 1 * 1 + 2 * 1 * 1 * 1) < s * (8 * (N * N)) :=
    Nat.mul_lt_mul_of_pos_left hW hs
  have h8 : s * (8 * (N * N)) = 2 * ((4 * s) * (N * N)) := by
    rw [← Nat.mul_assoc s 8 (N * N), Nat.mul_comm s 8]
    have h8s : 8 * s = 2 * (4 * s) := by omega
    rw [h8s, Nat.mul_assoc 2 (4 * s) (N * N)]
  have hN3 : (4 * s) * (N * N) < N * (N * N) :=
    Nat.mul_lt_mul_of_pos_right hDim (Nat.mul_pos hNpos hNpos)
  have hFull : 2 * N * N * N = 2 * (N * (N * N)) := by simp only [Nat.mul_assoc]
  rw [hFull]
  omega

end WoodburyInv
