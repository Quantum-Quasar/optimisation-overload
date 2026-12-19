/-
  Formal Proofs for Top-K / JumpReLU Sparse Autoencoder (SAE) Fused Kernels & Feature Steering
  Pure Lean 4.36.0 core (Init only) — zero Mathlib, zero sorry, zero custom axioms.
-/

namespace MechanisticSAE

/-- Theorem 1: Sparse decoder FLOPs (2 * B * k * d) is strictly less than dense decoder FLOPs
    (2 * B * M * d) whenever k < M and B > 0 and d > 0. -/
theorem sparse_decoder_strictly_fewer_flops (B k M d : Nat)
    (hB : 0 < B) (hd : 0 < d) (hkM : k < M) :
    2 * B * k * d < 2 * B * M * d := by
  have h2B : 0 < 2 * B := Nat.mul_pos (by decide) hB
  have h1 : 2 * B * k < 2 * B * M := Nat.mul_lt_mul_of_pos_left hkM h2B
  exact Nat.mul_lt_mul_of_pos_right h1 hd

/-- Theorem 2: Exact 16,384x activation memory reduction at M = 1,048,576, k = 64. -/
theorem activation_memory_reduction_1m_exact (B : Nat) :
    B * 1048576 = 16384 * (B * 64) := by
  have h : 1048576 = 16384 * 64 := by decide
  rw [h, ← Nat.mul_assoc, Nat.mul_comm B 16384, Nat.mul_assoc]

/-- Theorem 3: Streaming tiled Top-K peak buffer B * (T_M + k) is strictly smaller than
    dense activation buffer B * M whenever T_M + k < M and B > 0. -/
theorem tiled_topk_peak_strictly_less_dense (B TM k M : Nat)
    (hB : 0 < B) (hlt : TM + k < M) :
    B * (TM + k) < B * M := by
  exact Nat.mul_lt_mul_of_pos_left hlt hB

/-- Theorem 4: Exact algebraic equivalence of residual-preserving zero-copy delta steering.
    For any activation x, SAE reconstruction x_hat, and sparse steering delta:
    (x_hat + delta) + (x - x_hat) = x + delta. -/
theorem delta_steering_exact_equivalence (x x_hat delta : Int) :
    (x_hat + delta) + (x - x_hat) = x + delta := by
  omega

/-- Theorem 5: Sparse feature steering FLOP reduction (|S| * d < M * d for |S| < M, d > 0). -/
theorem sparse_steering_strictly_fewer_flops (S M d : Nat)
    (hSM : S < M) (hd : 0 < d) :
    S * d < M * d := by
  exact Nat.mul_lt_mul_of_pos_right hSM hd

/-- Theorem 6: Concrete 262,144x steering FLOP speedup at M = 1,048,576, |S| = 4. -/
theorem steering_1m_exact_262144x :
    1048576 = 262144 * 4 := by
  decide

/-- Theorem 7: L1 soft-thresholding shrinkage bias.
    For any active feature z > lam > 0, soft-thresholding (z - lam) is strictly less than z,
    introducing exact shrinkage bias lam > 0. -/
theorem l1_soft_threshold_strict_shrinkage (z lam : Nat) (hlam : 0 < lam) (hz : lam <= z) :
    z - lam < z := by
  omega

/-- Theorem 8: JumpReLU unbiased gating property.
    JumpReLU(z, theta) = if z >= theta then z else 0 preserves active amplitudes verbatim
    with 0 shrinkage bias whenever z >= theta. -/
def jumpReLU (z theta : Nat) : Nat :=
  if theta <= z then z else 0

theorem jumprelu_unbiased_above_threshold (z theta : Nat) (h : theta <= z) :
    jumpReLU z theta = z := by
  unfold jumpReLU
  simp [h]

/-- Theorem 9: JumpReLU exact zeroing below threshold. -/
theorem jumprelu_zero_below_threshold (z theta : Nat) (h : z < theta) :
    jumpReLU z theta = 0 := by
  unfold jumpReLU
  have hnot : ¬ (theta <= z) := by omega
  simp [hnot]

/-- Theorem 10: AuxK dead-latent recovery keeps total backward active latents (k + k_aux)
    strictly below M whenever k + k_aux < M (e.g., 64 + 512 = 576 << 1,048,576). -/
theorem auxk_active_budget_sparse_1m :
    64 + 512 < 1048576 := by
  decide

end MechanisticSAE
