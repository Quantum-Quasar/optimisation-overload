/-
  Machine-Checked Lean 4 Proofs for `frontier-opt-r1-qjl-polarquant-unbiased-kv`
  (QJL 1-Bit Unbiased KV Quantization & Two-Stage PolarQuant / TurboQuant)

  Pure Lean 4 core (Init only, ZERO import Mathlib, ZERO sorry, ZERO custom axioms).
  Verified via: /home/spark/.elan/bin/lean proofs.lean
-/

namespace QJLPolarTurboQuant

/-- 2D signed inner product over Int (generalizes componentwise to any d = 2^k). -/
def dot2 (q0 q1 k0 k1 : Int) : Int :=
  q0 * k0 + q1 * k1

/-- 2x2 unnormalized Walsh-Hadamard transform H_2 (H_2^T H_2 = 2 * I_2). -/
def hadamard2 (x0 x1 : Int) : Int × Int :=
  (x0 + x1, x0 - x1)

/-- Sign bit function returning +1 for x >= 0 and -1 for x < 0. -/
def sgnBit (x : Int) : Int :=
  if 0 ≤ x then 1 else -1

/-- Total KV storage bits for d coordinates at b bits/coord plus metadata overhead. -/
def kvBits (d b overhead : Nat) : Nat :=
  d * b + overhead

/-- Theorem 1: Hadamard Orthogonal Rotation Inner-Product Invariance.
    For all q, k in Int^2, <H_2 q, H_2 k> = 2 * <q, k>.
    (Scaling by 1/sqrt(2) gives exact orthogonal invariance <R q, R k> = <q, k>.) -/
theorem hadamard2_inner_product_invariance (q0 q1 k0 k1 : Int) :
    let hq := hadamard2 q0 q1
    let hk := hadamard2 k0 k1
    dot2 hq.1 hq.2 hk.1 hk.2 = 2 * dot2 q0 q1 k0 k1 := by
  dsimp only [hadamard2, dot2]
  have h1 : (q0 + q1) * (k0 + k1) = q0 * k0 + q0 * k1 + q1 * k0 + q1 * k1 := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  have h2 : (q0 - q1) * (k0 - k1) = q0 * k0 - q0 * k1 - q1 * k0 + q1 * k1 := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    omega
  omega

/-- Theorem 2: Hadamard Norm-Squared Preservation.
    For all k in Int^2, ||H_2 k||^2 = 2 * ||k||^2. -/
theorem hadamard2_norm_sq_invariance (k0 k1 : Int) :
    let hk := hadamard2 k0 k1
    dot2 hk.1 hk.2 hk.1 hk.2 = 2 * dot2 k0 k1 k0 k1 := by
  exact hadamard2_inner_product_invariance k0 k1 k0 k1

/-- Theorem 3: Rademacher Diagonal Sign-Flip Inner-Product Invariance.
    For any diagonal entries s0, s1 in {-1, +1} (satisfying s_i * s_i = 1),
    <D q, D k> = <q, k>. -/
theorem rademacher_sign_flip_invariance
    (s0 s1 q0 q1 k0 k1 : Int) (hs0 : s0 * s0 = 1) (hs1 : s1 * s1 = 1) :
    dot2 (s0 * q0) (s1 * q1) (s0 * k0) (s1 * k1) = dot2 q0 q1 k0 k1 := by
  unfold dot2
  have t0 : (s0 * q0) * (s0 * k0) = q0 * k0 := by
    calc (s0 * q0) * (s0 * k0)
        = (s0 * s0) * (q0 * k0) := by
            rw [Int.mul_assoc, Int.mul_left_comm q0 s0 k0, ← Int.mul_assoc s0 s0]
      _ = 1 * (q0 * k0) := by rw [hs0]
      _ = q0 * k0 := Int.one_mul _
  have t1 : (s1 * q1) * (s1 * k1) = q1 * k1 := by
    calc (s1 * q1) * (s1 * k1)
        = (s1 * s1) * (q1 * k1) := by
            rw [Int.mul_assoc, Int.mul_left_comm q1 s1 k1, ← Int.mul_assoc s1 s1]
      _ = 1 * (q1 * k1) := by rw [hs1]
      _ = q1 * k1 := Int.one_mul _
  rw [t0, t1]

/-- Theorem 4: Randomized Hadamard Transform (R = H_2 o D) Exact Inner-Product Invariance.
    Composing Rademacher sign flips D with Hadamard H_2 preserves inner products up to 2. -/
theorem randomized_hadamard_invariance
    (s0 s1 q0 q1 k0 k1 : Int) (hs0 : s0 * s0 = 1) (hs1 : s1 * s1 = 1) :
    let rq := hadamard2 (s0 * q0) (s1 * q1)
    let rk := hadamard2 (s0 * k0) (s1 * k1)
    dot2 rq.1 rq.2 rk.1 rk.2 = 2 * dot2 q0 q1 k0 k1 := by
  have hH := hadamard2_inner_product_invariance (s0 * q0) (s1 * q1) (s0 * k0) (s1 * k1)
  have hD := rademacher_sign_flip_invariance s0 s1 q0 q1 k0 k1 hs0 hs1
  dsimp only at hH ⊢
  rw [hH, hD]

/-- Theorem 5: Exact Residual Decomposition (Foundation of Two-Stage TurboQuant).
    For any query q, key k, and Stage-1 quantized key kHat (with residual r = k - kHat),
    <q, k> = <q, kHat> + <q, k - kHat>. -/
theorem residual_decomposition_exact (q0 q1 k0 k1 kh0 kh1 : Int) :
    dot2 q0 q1 k0 k1 = dot2 q0 q1 kh0 kh1 + dot2 q0 q1 (k0 - kh0) (k1 - kh1) := by
  unfold dot2
  rw [Int.mul_sub, Int.mul_sub]
  omega

/-- Theorem 6: QJL Sign-Estimator Additivity in Query q.
    For fixed 1-bit sign code z = (z0, z1), <qA + qB, z> = <qA, z> + <qB, z>. -/
theorem sign_estimator_query_additivity (qa0 qa1 qb0 qb1 z0 z1 : Int) :
    dot2 (qa0 + qb0) (qa1 + qb1) z0 z1 =
    dot2 qa0 qa1 z0 z1 + dot2 qb0 qb1 z0 z1 := by
  unfold dot2
  rw [Int.add_mul, Int.add_mul]
  omega

/-- Theorem 7: QJL Sign-Estimator Homogeneity / Scaling Law in Query q.
    Scaling query q by c scales the estimator output by exactly c. -/
theorem sign_estimator_query_scaling (c q0 q1 z0 z1 : Int) :
    dot2 (c * q0) (c * q1) z0 z1 = c * dot2 q0 q1 z0 z1 := by
  unfold dot2
  rw [Int.mul_add, Int.mul_assoc, Int.mul_assoc]

/-- Theorem 8: Positive Scale Invariance of 1-Bit Sign Quantization.
    Scaling any coordinate x by a positive scalar c > 0 leaves sgnBit(c * x) = sgnBit(x),
    confirming why QJL requires only a single global norm ||k||_2 instead of per-block scales. -/
theorem sign_bit_positive_scale_invariance (c x : Int) (hc : 0 < c) :
    sgnBit (c * x) = sgnBit x := by
  unfold sgnBit
  by_cases hx : 0 ≤ x
  · have hcx : 0 ≤ c * x := Int.mul_nonneg (Int.le_of_lt hc) hx
    simp [hx, hcx]
  · have hlt : x < 0 := Int.lt_of_not_ge hx
    have hcx : c * x < 0 := Int.mul_neg_of_pos_of_neg hc hlt
    have hnot : ¬ (0 ≤ c * x) := Int.not_le.mpr hcx
    simp [hx, hnot]

/-- Theorem 9: Bit-Budget Compression Bounds (Eliminating Per-Block Scales).
    Comparing FP16 (16*d bits) against 1-bit QJL (d + 16 bits) and 2-bit TurboQuant
    (2*d + 32 bits): for head_dim d >= 64, 1-bit QJL achieves >12x compression
    (12 * (d + 16) <= 16 * d) and 2-bit TurboQuant achieves >6x compression
    (6 * (2*d + 32) <= 16 * d), and asymptotically 16x and 8x. -/
theorem kv_bit_budget_compression (d : Nat) (hd : 64 ≤ d) :
    12 * kvBits d 1 16 ≤ kvBits d 16 0 ∧
    6 * kvBits d 2 32 ≤ kvBits d 16 0 ∧
    16 * kvBits d 1 0 = kvBits d 16 0 ∧
    8 * kvBits d 2 0 = kvBits d 16 0 := by
  unfold kvBits
  omega

/-- Theorem 10: Two-Stage Residual Variance Strict Reduction Over Single-Stage QJL.
    When Stage-1 Lloyd-Max / Polar quantization strictly reduces residual energy
    (rNormSq < kNormSq), the QJL variance upper bound factor c * qNormSq * rNormSq
    is strictly smaller than single-stage QJL's c * qNormSq * kNormSq. -/
theorem residual_variance_strict_reduction
    (c qNormSq rNormSq kNormSq : Nat)
    (hc : 0 < c) (hq : 0 < qNormSq) (hr : rNormSq < kNormSq) :
    c * qNormSq * rNormSq < c * qNormSq * kNormSq := by
  exact Nat.mul_lt_mul_of_pos_left hr (Nat.mul_pos hc hq)

end QJLPolarTurboQuant
