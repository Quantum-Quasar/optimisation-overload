/-
  SOAP: Shampoo-Eigenbasis Adam with Amortized QR/Power-Iteration Preconditioner
  Pure Lean 4 formal proofs (Init only — NO Mathlib, NO sorry, NO custom axiom).

  Covers:
  1. Kronecker-factored preconditioner memory collapse: m^2 + n^2 < (m * n)^2
  2. Exact rotation invariance of Frobenius norm: ||Q_L^T G Q_R||_F^2 = ||G||_F^2
  3. Algebraic equivalence of diagonal Adam in eigenbasis Q to Kronecker-rotated
     preconditioning Q diag(v) Q^T, plus symmetry, PSD descent property, and
     identity reduction to standard Adam.
  4. Amortized eigensolver FLOP collapse (factor T) and QR subspace-iteration
     complexity dominance over full O(d^3) tridiagonalization.
-/

namespace SoapShampooEigenbasis

/-! ## 1. Kronecker-Factored Preconditioner Memory Collapse -/

/-- Theorem 1: For any layer dimensions m >= 2 and n >= 2, storing Shampoo/SOAP's
    Kronecker factors (L in R^{m x m} and R in R^{n x n}) requires strictly less
    memory than the full Hessian (R^{(mn) x (mn)}): m^2 + n^2 < (m * n)^2. -/
theorem kronecker_memory_collapse (m n : Nat) (hm : m >= 2) (hn : n >= 2) :
    m * m + n * n < (m * n) * (m * n) := by
  have hm2 : 4 <= m * m := by
    have h1 : 2 * 2 <= m * m := Nat.mul_le_mul hm hm
    omega
  have hn2 : 4 <= n * n := by
    have h1 : 2 * 2 <= n * n := Nat.mul_le_mul hn hn
    omega
  have ha : 4 * (m * m) <= (m * m) * (n * n) := by
    have h := Nat.mul_le_mul_left (m * m) hn2
    have heq : (m * m) * 4 = 4 * (m * m) := Nat.mul_comm (m * m) 4
    omega
  have hb : 4 * (n * n) <= (m * m) * (n * n) := by
    have h := Nat.mul_le_mul_right (n * n) hm2
    exact h
  have hprod : (m * n) * (m * n) = (m * m) * (n * n) := by ac_rfl
  omega

/-- Theorem 2: For any square layer d x d with 2 * k <= d^2, the full Hessian
    consumes at least k times the memory of the Kronecker factor pair (L, R). -/
theorem kronecker_memory_ratio_bound (d k : Nat) (hk : 2 * k <= d * d) :
    k * (d * d + d * d) <= (d * d) * (d * d) := by
  have h1 : k * (d * d + d * d) = (2 * k) * (d * d) := by
    have h2 : d * d + d * d = 2 * (d * d) := by omega
    rw [h2]
    ac_rfl
  rw [h1]
  exact Nat.mul_le_mul_right (d * d) hk

/-- Theorem 3: Concrete asymptotic witness — for d >= 8 (e.g., 64, 128, 4096),
    Kronecker factoring collapses preconditioner memory by at least 32x. -/
theorem kronecker_memory_collapse_32x (d : Nat) (hd : d >= 8) :
    32 * (d * d + d * d) <= (d * d) * (d * d) := by
  have hd2 : 64 <= d * d := by
    have h := Nat.mul_le_mul hd hd
    omega
  exact kronecker_memory_ratio_bound d 32 (by omega)

/-! ## 2. Exact 2x2 Matrix & Vector Algebra over Int -/

structure Vec2 where
  v0 : Int
  v1 : Int
  deriving DecidableEq, Repr

structure Mat2 where
  a00 : Int
  a01 : Int
  a10 : Int
  a11 : Int
  deriving DecidableEq, Repr

def id2 : Mat2 := ⟨1, 0, 0, 1⟩

def diag2 (d0 d1 : Int) : Mat2 := ⟨d0, 0, 0, d1⟩

def transpose (A : Mat2) : Mat2 :=
  ⟨A.a00, A.a10, A.a01, A.a11⟩

def matMul (A B : Mat2) : Mat2 :=
  ⟨A.a00 * B.a00 + A.a01 * B.a10, A.a00 * B.a01 + A.a01 * B.a11,
   A.a10 * B.a00 + A.a11 * B.a10, A.a10 * B.a01 + A.a11 * B.a11⟩

def matVec (A : Mat2) (x : Vec2) : Vec2 :=
  ⟨A.a00 * x.v0 + A.a01 * x.v1, A.a10 * x.v0 + A.a11 * x.v1⟩

def dot2 (x y : Vec2) : Int :=
  x.v0 * y.v0 + x.v1 * y.v1

def trace (A : Mat2) : Int :=
  A.a00 + A.a11

def frobSq (A : Mat2) : Int :=
  A.a00 * A.a00 + A.a01 * A.a01 + A.a10 * A.a10 + A.a11 * A.a11

private theorem int_sq_nonneg (x : Int) : 0 <= x * x := by
  cases Int.le_total 0 x with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hneg : 0 <= -x := by omega
    have hmul : 0 <= (-x) * (-x) := Int.mul_nonneg hneg hneg
    have heq : (-x) * (-x) = x * x := Int.neg_mul_neg x x
    omega

private theorem matMul_assoc (A B C : Mat2) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  cases A; cases B; cases C
  simp only [matMul, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    simp only [Int.mul_assoc]
    omega
  · rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    simp only [Int.mul_assoc]
    omega
  · rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    simp only [Int.mul_assoc]
    omega
  · rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    simp only [Int.mul_assoc]
    omega

private theorem transpose_matMul (A B : Mat2) :
    transpose (matMul A B) = matMul (transpose B) (transpose A) := by
  cases A; cases B
  simp only [transpose, matMul, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [Int.mul_comm]

private theorem transpose_transpose (A : Mat2) :
    transpose (transpose A) = A := by
  cases A
  rfl

private theorem matMul_id2 (A : Mat2) : matMul A id2 = A := by
  cases A
  simp only [matMul, id2, Int.mul_one, Int.mul_zero, Int.add_zero, Int.zero_add]

private theorem id2_matMul (A : Mat2) : matMul id2 A = A := by
  cases A
  simp only [matMul, id2, Int.one_mul, Int.zero_mul, Int.add_zero, Int.zero_add]

/-- Theorem 4: Squared Frobenius norm equals Tr(A^T A). -/
theorem frobSq_eq_trace_tA_A (A : Mat2) :
    frobSq A = trace (matMul (transpose A) A) := by
  cases A
  simp only [frobSq, trace, matMul, transpose]
  omega

/-- Theorem 5: Cyclic invariance of trace: Tr(A B) = Tr(B A). -/
theorem trace_mul_comm (A B : Mat2) :
    trace (matMul A B) = trace (matMul B A) := by
  rcases A with ⟨a00, a01, a10, a11⟩
  rcases B with ⟨b00, b01, b10, b11⟩
  simp only [trace, matMul]
  have h1 : a00 * b00 = b00 * a00 := Int.mul_comm _ _
  have h2 : a01 * b10 = b10 * a01 := Int.mul_comm _ _
  have h3 : a10 * b01 = b01 * a10 := Int.mul_comm _ _
  have h4 : a11 * b11 = b11 * a11 := Int.mul_comm _ _
  omega

/-- Theorem 6: Exact rotation invariance of Frobenius norm under SOAP's
    two-sided Kronecker eigenbasis transform G' = Q_L^T G Q_R:
    ||Q_L^T G Q_R||_F^2 = ||G||_F^2 whenever Q_L Q_L^T = I and Q_R Q_R^T = I. -/
theorem kronecker_rotation_frobSq_invariance (QL QR G : Mat2)
    (hL : matMul QL (transpose QL) = id2)
    (hR : matMul QR (transpose QR) = id2) :
    frobSq (matMul (matMul (transpose QL) G) QR) = frobSq G := by
  rw [frobSq_eq_trace_tA_A, frobSq_eq_trace_tA_A]
  rw [transpose_matMul, transpose_matMul, transpose_transpose]
  rw [matMul_assoc (transpose QR) (matMul (transpose G) QL) (matMul (matMul (transpose QL) G) QR)]
  rw [trace_mul_comm (transpose QR)]
  rw [matMul_assoc (matMul (transpose G) QL) (matMul (matMul (transpose QL) G) QR) (transpose QR)]
  rw [matMul_assoc (matMul (transpose QL) G) QR (transpose QR)]
  rw [hR, matMul_id2]
  rw [matMul_assoc (transpose G) QL (matMul (transpose QL) G)]
  rw [← matMul_assoc QL (transpose QL) G]
  rw [hL, id2_matMul]

/-- Theorem 7: Squared Frobenius norm is always non-negative. -/
theorem frobSq_nonneg (A : Mat2) : 0 <= frobSq A := by
  rcases A with ⟨a00, a01, a10, a11⟩
  simp only [frobSq]
  have h0 := int_sq_nonneg a00
  have h1 := int_sq_nonneg a01
  have h2 := int_sq_nonneg a10
  have h3 := int_sq_nonneg a11
  omega

/-! ## 3. Equivalence of Eigenbasis Diagonal Adam to Kronecker-Rotated Preconditioning -/

private theorem matVec_matMul (A B : Mat2) (x : Vec2) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  cases A; cases B; cases x
  simp only [matVec, matMul, Vec2.mk.injEq]
  refine ⟨?_, ?_⟩
  · rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    simp only [Int.mul_assoc]
    omega
  · rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    simp only [Int.mul_assoc]
    omega

private theorem dot2_matVec_transpose (Q : Mat2) (x y : Vec2) :
    dot2 x (matVec Q y) = dot2 (matVec (transpose Q) x) y := by
  rcases Q with ⟨a00, a01, a10, a11⟩
  rcases x with ⟨x0, x1⟩
  rcases y with ⟨y0, y1⟩
  simp only [dot2, matVec, transpose]
  rw [Int.mul_add, Int.mul_add, Int.add_mul, Int.add_mul]
  have c1 : x0 * (a00 * y0) = a00 * x0 * y0 := by ac_rfl
  have c2 : x0 * (a01 * y1) = a01 * x0 * y1 := by ac_rfl
  have c3 : x1 * (a10 * y0) = a10 * x1 * y0 := by ac_rfl
  have c4 : x1 * (a11 * y1) = a11 * x1 * y1 := by ac_rfl
  omega

/-- Theorem 8: Running diagonal Adam scaling D = diag(d0, d1) inside eigenbasis Q
    (project g' = Q^T g, scale u' = D g', unproject u = Q u') is algebraically
    identical to applying the dense rotated preconditioner P = Q D Q^T to g. -/
theorem soap_eigenbasis_adam_equiv_precond (Q : Mat2) (d0 d1 : Int) (g : Vec2) :
    matVec Q (matVec (diag2 d0 d1) (matVec (transpose Q) g)) =
      matVec (matMul (matMul Q (diag2 d0 d1)) (transpose Q)) g := by
  rw [matVec_matMul, matVec_matMul]

/-- Theorem 9: Two-sided Kronecker equivalence — applying separable diagonal
    preconditioners (D_L, D_R) inside Shampoo's eigenbasis (Q_L, Q_R) and
    projecting back equals applying the rotated Kronecker preconditioners
    P_L = Q_L D_L Q_L^T and P_R = Q_R D_R Q_R^T directly to G. -/
theorem soap_two_sided_kronecker_equiv (QL QR G : Mat2) (dl0 dl1 dr0 dr1 : Int) :
    matMul (matMul QL (matMul (matMul (diag2 dl0 dl1) (matMul (matMul (transpose QL) G) QR)) (diag2 dr0 dr1))) (transpose QR) =
      matMul (matMul (matMul (matMul QL (diag2 dl0 dl1)) (transpose QL)) G)
             (matMul (matMul QR (diag2 dr0 dr1)) (transpose QR)) := by
  simp only [matMul_assoc]

/-- Theorem 10: The rotated eigenbasis preconditioner P = Q D Q^T is always
    symmetric: P^T = P. -/
theorem soap_precond_symmetric (Q : Mat2) (d0 d1 : Int) :
    transpose (matMul (matMul Q (diag2 d0 d1)) (transpose Q)) =
      matMul (matMul Q (diag2 d0 d1)) (transpose Q) := by
  have hdiag : transpose (diag2 d0 d1) = diag2 d0 d1 := rfl
  rw [transpose_matMul, transpose_matMul, transpose_transpose, hdiag, matMul_assoc]

/-- Theorem 11: Positive semi-definiteness (guaranteed descent direction) —
    if diagonal Adam scales d0 >= 0, d1 >= 0, then x^T (Q D Q^T) x >= 0
    for every gradient vector x. -/
theorem soap_precond_psd (Q : Mat2) (d0 d1 : Int) (hd0 : 0 <= d0) (hd1 : 0 <= d1) (x : Vec2) :
    0 <= dot2 x (matVec (matMul (matMul Q (diag2 d0 d1)) (transpose Q)) x) := by
  rw [← soap_eigenbasis_adam_equiv_precond, dot2_matVec_transpose]
  generalize matVec (transpose Q) x = y
  rcases y with ⟨y0, y1⟩
  simp only [dot2, matVec, diag2, Int.zero_mul, Int.add_zero, Int.zero_add]
  have h0 : 0 <= d0 * (y0 * y0) := Int.mul_nonneg hd0 (int_sq_nonneg y0)
  have h1 : 0 <= d1 * (y1 * y1) := Int.mul_nonneg hd1 (int_sq_nonneg y1)
  have e0 : y0 * (d0 * y0) = d0 * (y0 * y0) := by ac_rfl
  have e1 : y1 * (d1 * y1) = d1 * (y1 * y1) := by ac_rfl
  omega

/-- Theorem 12: At identity eigenbases Q_L = I, Q_R = I, SOAP reduces identically
    to standard coordinate-wise diagonal Adam scaling. -/
theorem soap_reduces_to_adam_at_identity (G : Mat2) (dl0 dl1 dr0 dr1 : Int) :
    matMul (matMul id2 (matMul (matMul (diag2 dl0 dl1) (matMul (matMul (transpose id2) G) id2)) (diag2 dr0 dr1))) (transpose id2) =
      matMul (matMul (diag2 dl0 dl1) G) (diag2 dr0 dr1) := by
  have htid : transpose id2 = id2 := rfl
  rw [htid, id2_matMul, matMul_id2, id2_matMul, matMul_id2]

/-! ## 4. Amortized Eigensolver FLOP Collapse & QR Power-Iteration Dominance -/

/-- Theorem 13: Periodic eigendecomposition refresh every T steps reduces
    eigensolver cost over K windows (K * T steps) by an exact factor of T. -/
theorem amortized_eigensolver_cost_collapse (K T cEig : Nat) :
    T * (K * cEig) = (K * T) * cEig := by
  ac_rfl

/-- Theorem 14: For K >= 1 windows, refresh period T >= 2, and non-zero
    eigensolver cost cEig >= 1, periodic refresh is strictly cheaper than
    per-step Shampoo eigendecomposition. -/
theorem amortized_strict_cost_reduction (K T cEig : Nat)
    (hK : K >= 1) (hT : T >= 2) (hC : cEig >= 1) :
    K * cEig < (K * T) * cEig := by
  have hKC : 1 <= K * cEig := Nat.mul_le_mul hK hC
  have hmul : 2 * (K * cEig) <= T * (K * cEig) := Nat.mul_le_mul_right (K * cEig) hT
  have heq : T * (K * cEig) = (K * T) * cEig := amortized_eigensolver_cost_collapse K T cEig
  omega

/-- Theorem 15: QR subspace iteration (cost cQR * d^3) strictly avoids full
    symmetric tridiagonalization + eigensolver (cost cEigh * d^3) whenever
    cQR < cEigh and d >= 1. -/
theorem qr_power_iter_beats_full_eigh (d cQR cEigh : Nat)
    (hd : d >= 1) (hcoeff : cQR < cEigh) :
    cQR * (d * d * d) < cEigh * (d * d * d) := by
  have hd3 : 1 <= d * d * d := by
    have hd2 : 1 <= d * d := Nat.mul_le_mul hd hd
    exact Nat.mul_le_mul hd2 hd
  have h1 : cQR + 1 <= cEigh := hcoeff
  have h2 : (cQR + 1) * (d * d * d) <= cEigh * (d * d * d) :=
    Nat.mul_le_mul_right (d * d * d) h1
  have h3 : (cQR + 1) * (d * d * d) = cQR * (d * d * d) + d * d * d := by
    rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Theorem 16: Full per-window FLOP dominance — over a T-step window, SOAP
    (T rotated Adam steps + 1 QR refresh) is strictly cheaper than per-step
    Shampoo (T rotated Adam steps + T full eigh calls) whenever T >= 1 and
    cQR < T * cEigh. -/
theorem soap_total_window_cost_beats_shampoo (T cStep cQR cEigh : Nat)
    (hdom : cQR < T * cEigh) :
    T * cStep + cQR < T * (cStep + cEigh) := by
  rw [Nat.mul_add]
  omega

end SoapShampooEigenbasis
