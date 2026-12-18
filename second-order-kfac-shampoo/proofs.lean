/-
  Machine-Checked Lean 4 Proofs for Second-Order Optimizers
  (Distributed Shampoo / SOAP / K-FAC Amortization & Coupled-Newton Stability)

  Pure Lean 4 core (Init only, ZERO Mathlib, ZERO sorry, ZERO custom axioms).
  Verified via: /usr/bin/lean second-order-kfac-shampoo/proofs.lean
-/

namespace SecondOrderProofs

/-- Theorem 1: Strict monotonicity of amortized per-step cost.
    C_step(T) = C_0 + C_inv / T satisfies C_step(T2) < C_step(T1) whenever
    C_inv > 0 and 0 < T1 < T2.
    Cleared of denominators (multiplying by T1 * T2 > 0):
      (C_0 * T2 + C_inv) * T1 < (C_0 * T1 + C_inv) * T2. -/
theorem amortized_step_cost_strict_monotone
    (c0 c_inv t1 t2 : Nat)
    (hc : 0 < c_inv)
    (ht : t1 < t2) :
    (c0 * t2 + c_inv) * t1 < (c0 * t1 + c_inv) * t2 := by
  have h1 : (c0 * t2 + c_inv) * t1 = c0 * t2 * t1 + c_inv * t1 := Nat.add_mul _ _ _
  have h2 : (c0 * t1 + c_inv) * t2 = c0 * t1 * t2 + c_inv * t2 := Nat.add_mul _ _ _
  have hcomm : c0 * t2 * t1 = c0 * t1 * t2 := by
    rw [Nat.mul_assoc, Nat.mul_comm t2 t1, ← Nat.mul_assoc]
  have hlt : c_inv * t1 < c_inv * t2 := Nat.mul_lt_mul_of_pos_left ht hc
  rw [h1, h2, hcomm]
  exact Nat.add_lt_add_left hlt _

/-- Theorem 2: Exact amortization overhead crossover bound.
    The amortized inversion overhead C_inv / T is at most (num / den) * C_0
    iff den * C_inv <= num * C_0 * T. In particular, for any T >= T_star
    where den * C_inv <= num * C_0 * T_star, the overhead budget holds. -/
theorem amortization_overhead_crossover
    (c0 c_inv num den t_star t : Nat)
    (h_star : den * c_inv ≤ num * c0 * t_star)
    (h_ge : t_star ≤ t) :
    den * c_inv ≤ num * c0 * t := by
  have h_mono : num * c0 * t_star ≤ num * c0 * t := Nat.mul_le_mul_left (num * c0) h_ge
  exact Nat.le_trans h_star h_mono

/-- Theorem 3: Kronecker preconditioner memory strictly beats full Hessian memory.
    For any linear layer of shape (m, n) with m >= 2 and n >= 2,
    Kronecker state m^2 + n^2 is strictly smaller than full Hessian state (m * n)^2. -/
theorem kronecker_memory_lt_full_hessian
    (m n : Nat)
    (hm : 2 ≤ m)
    (hn : 2 ≤ n) :
    m * m + n * n < (m * n) * (m * n) := by
  have hm2 : 4 ≤ m * m := Nat.mul_le_mul hm hm
  have hn2 : 4 ≤ n * n := Nat.mul_le_mul hn hn
  have hmn : (m * n) * (m * n) = (m * m) * (n * n) := by
    calc (m * n) * (m * n)
        = m * (n * (m * n)) := Nat.mul_assoc _ _ _
      _ = m * ((m * n) * n) := by rw [Nat.mul_comm n (m * n)]
      _ = m * (m * (n * n)) := by rw [Nat.mul_assoc m n n]
      _ = (m * m) * (n * n) := (Nat.mul_assoc m m (n * n)).symm
  rw [hmn]
  -- Since a = m*m >= 4 and b = n*n >= 4, a + b < a * b
  -- Proof: a + b < 2*a + 2*b <= 4*a + ... even simpler: (a - 1)*(b - 1) >= 9 > 1
  have h1 : 2 * (m * m) ≤ (m * m) * (n * n) := by
    have hle : 2 ≤ n * n := Nat.le_trans (by decide : 2 ≤ 4) hn2
    calc 2 * (m * m) = (m * m) * 2 := Nat.mul_comm 2 (m * m)
      _ ≤ (m * m) * (n * n) := Nat.mul_le_mul_left (m * m) hle
  have h2 : 2 * (n * n) ≤ (m * m) * (n * n) := by
    have hle : 2 ≤ m * m := Nat.le_trans (by decide : 2 ≤ 4) hm2
    exact Nat.mul_le_mul_right (n * n) hle
  -- Better: since m*m >= 4 and n*n >= 4:
  -- m*m + n*n < 2*(m*m) + 2*(n*n) <= (m*m)*(n*n)
  have h4a : 2 * (m * m) + 2 * (n * n) ≤ (m * m) * (n * n) := by
    -- a*b = a*(b - 2) + 2*a >= 4*(b - 2) + 2*a? Use (a >= 4, b >= 4):
    -- 2*a <= a * (b / 2)? Simpler: write a = a' + 4, b = b' + 4
    obtain ⟨a', ha⟩ := Nat.exists_eq_add_of_le hm2
    obtain ⟨b', hb⟩ := Nat.exists_eq_add_of_le hn2
    rw [ha, hb]
    -- Expand (4 + a') * (4 + b') = 16 + 4*a' + 4*b' + a'*b'
    -- vs 2*(4 + a') + 2*(4 + b') = 16 + 2*a' + 2*b'
    have hexp : (4 + a') * (4 + b') = 16 + 4 * a' + 4 * b' + a' * b' := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
      omega
    rw [hexp]
    omega
  have hstrict : m * m + n * n < 2 * (m * m) + 2 * (n * n) := by omega
  exact Nat.lt_of_lt_of_le hstrict h4a

/-- Theorem 4: Block-diagonal preconditioner memory and eigh FLOP scaling identities.
    Splitting dimension d = k * b into k blocks of size b reduces:
      (a) memory from d^2 to k * b^2 (exact factor k reduction), and
      (b) O(d^3) eigendecomposition work from d^3 to k * b^3 (exact factor k^2 reduction). -/
theorem block_diagonal_memory_identity (k b : Nat) :
    k * (k * (b * b)) = (k * b) * (k * b) := by
  calc k * (k * (b * b))
      = (k * k) * (b * b) := (Nat.mul_assoc k k (b * b)).symm
    _ = k * (k * (b * b)) := Nat.mul_assoc k k (b * b)
    _ = k * ((b * k) * b) := by rw [← Nat.mul_assoc k b b, Nat.mul_comm k b]
    _ = k * (b * (k * b)) := by rw [Nat.mul_assoc b k b]
    _ = (k * b) * (k * b) := (Nat.mul_assoc k b (k * b)).symm

theorem block_diagonal_flop_identity (k b : Nat) :
    (k * k) * (k * (b * b * b)) = (k * b) * (k * b) * (k * b) := by
  have h2 : k * (k * (b * b)) = (k * b) * (k * b) := block_diagonal_memory_identity k b
  calc (k * k) * (k * (b * b * b))
      = k * (k * (k * (b * b * b))) := Nat.mul_assoc k k _
    _ = k * (k * (k * (b * b) * b)) := by rw [Nat.mul_assoc k (b * b) b]
    _ = k * ((k * (k * (b * b))) * b) := by rw [← Nat.mul_assoc k (k * (b * b)) b]
    _ = k * (((k * b) * (k * b)) * b) := by rw [h2]
    _ = ((k * b) * (k * b)) * (k * b) := by
        rw [Nat.mul_comm k (((k * b) * (k * b)) * b), Nat.mul_assoc, Nat.mul_comm b k]

/-- Theorem 5: Coupled Newton-Schulz inverse 4th-root algebraic invariant.
    For any commuting elements (scalar / simultaneously diagonalizable eigenbasis)
    represented over Int, if X^4 * A = M, then after one Coupled Newton step
    X' = X * S and M' = S^4 * M (for any polynomial factor S, e.g., scaled 5 - M),
    the exact invariant (X')^4 * A = M' is preserved. -/
theorem coupled_newton_inv4_invariant (x a m s : Int)
    (h_inv : (x * x * x * x) * a = m) :
    ((x * s) * (x * s) * (x * s) * (x * s)) * a = (s * s * s * s) * m := by
  have hpow : (x * s) * (x * s) * (x * s) * (x * s) = (s * s * s * s) * (x * x * x * x) := by
    have h2 : (x * s) * (x * s) = (s * s) * (x * x) := by
      calc (x * s) * (x * s)
          = x * (s * (x * s)) := Int.mul_assoc _ _ _
        _ = x * ((x * s) * s) := by rw [Int.mul_comm s (x * s)]
        _ = x * (x * (s * s)) := by rw [Int.mul_assoc x s s]
        _ = (x * x) * (s * s) := (Int.mul_assoc x x (s * s)).symm
        _ = (s * s) * (x * x) := Int.mul_comm _ _
    have h4 : ((x * s) * (x * s)) * ((x * s) * (x * s)) = (s * s * s * s) * (x * x * x * x) := by
      rw [h2]
      calc ((s * s) * (x * x)) * ((s * s) * (x * x))
          = (s * s) * ((x * x) * ((s * s) * (x * x))) := Int.mul_assoc _ _ _
        _ = (s * s) * (((s * s) * (x * x)) * (x * x)) := by rw [Int.mul_comm (x * x) ((s * s) * (x * x))]
        _ = (s * s) * ((s * s) * ((x * x) * (x * x))) := by rw [Int.mul_assoc (s * s) (x * x) (x * x)]
        _ = ((s * s) * (s * s)) * ((x * x) * (x * x)) := (Int.mul_assoc _ _ _).symm
        _ = (s * s * s * s) * (x * x * x * x) := by
            rw [← Int.mul_assoc (s * s) s s, ← Int.mul_assoc (x * x) x x]
    calc (x * s) * (x * s) * (x * s) * (x * s)
        = ((x * s) * (x * s)) * ((x * s) * (x * s)) := by rw [Int.mul_assoc ((x * s) * (x * s)) (x * s) (x * s)]
      _ = (s * s * s * s) * (x * x * x * x) := h4
  rw [hpow, Int.mul_assoc, h_inv]

/-- Theorem 6: Tikhonov damping preserves positive definiteness and strictly
    improves the condition number.
    (a) For any lambda_min >= 0 and eps > 0, lambda_min + eps > 0.
    (b) For 0 < lambda_min < lambda_max and eps > 0:
          (lambda_max + eps) / (lambda_min + eps) < lambda_max / lambda_min
        expressed without division as:
          (lambda_max + eps) * lambda_min < lambda_max * (lambda_min + eps). -/
theorem tikhonov_pd_preservation (lam_min eps : Nat) (heps : 0 < eps) :
    0 < lam_min + eps := by
  omega

theorem tikhonov_condition_number_strict_improvement
    (lam_min lam_max eps : Nat)
    (h_lt : lam_min < lam_max)
    (h_eps : 0 < eps) :
    (lam_max + eps) * lam_min < lam_max * (lam_min + eps) := by
  rw [Nat.add_mul, Nat.mul_add]
  have h1 : eps * lam_min < eps * lam_max := Nat.mul_lt_mul_of_pos_left h_lt h_eps
  rw [Nat.mul_comm eps lam_max] at h1
  exact Nat.add_lt_add_left h1 (lam_max * lam_min)

/-- Theorem 7: Off-diagonal Frobenius energy Pythagorean bound for AdaFreq-SOAP.
    If total_sq = diag_sq + offdiag_sq (in exact squared norm), then
    offdiag_sq <= total_sq and offdiag_sq = total_sq - diag_sq. -/
theorem offdiag_frobenius_pythagoras (total_sq diag_sq offdiag_sq : Nat)
    (h_pyth : total_sq = diag_sq + offdiag_sq) :
    offdiag_sq ≤ total_sq ∧ total_sq - diag_sq = offdiag_sq := by
  constructor <;> omega

end SecondOrderProofs
