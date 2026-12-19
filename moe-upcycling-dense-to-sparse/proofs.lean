/-!
# Formal Proofs: Sparse Upcycling from Dense Checkpoints — Router Warm-Start & Expert Symmetry Breaking
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace MoeUpcyclingDenseToSparse

/-- Theorem 1: Normalized convex combination of identical expert outputs (`g1 + g2 = S`) preserves exact dense output `S * y`. -/
theorem normalized_identical_experts_exact_parity (g1 g2 S y : Nat)
    (hnorm : g1 + g2 = S) :
    g1 * y + g2 * y = S * y := by
  rw [← Nat.add_mul, hnorm]

/-- Theorem 2: Paired anti-symmetric perturbation `(w + d) + (w - d)` cancels exactly to `2 * w` over integers. -/
theorem antisymmetric_perturbation_cancels_exact (w d : Int) :
    (w + d) + (w - d) = 2 * w := by
  omega

/-- Theorem 3: Any nonzero anti-symmetric perturbation `d > 0` strictly separates paired experts (`(w + d) - (w - d) = 2 * d > 0`). -/
theorem antisymmetric_perturbation_breaks_symmetry (w d : Int) (hd : 0 < d) :
    0 < (w + d) - (w - d) := by
  omega

/-- Theorem 4: Zero-noise clone with identical gradients (`w1 = w2`, `g1 = g2`) stays permanently locked in symmetry. -/
theorem identical_grad_preserves_symmetry_trap (w1 w2 g1 g2 : Int)
    (hw : w1 = w2) (hg : g1 = g2) :
    w1 - g1 = w2 - g2 := by
  omega

/-- Theorem 5: Distinct per-expert gradients (`g1 != g2`) from a warm-started router break symmetry in a single step. -/
theorem distinct_router_grads_break_symmetry_one_step (w g1 g2 : Int)
    (hneq : g1 ≠ g2) :
    w - g1 ≠ w - g2 := by
  omega

/-- Theorem 6: Unnormalized top-`k` routing (`0 < k < E`) shrinks step-0 output strictly below the dense output `E * y`. -/
theorem unnormalized_topk_shrinks_step0_output (k E y : Nat)
    (hk : k < E) (hy : 0 < y) :
    k * y < E * y := by
  exact Nat.mul_lt_mul_of_pos_right hk hy

/-- Theorem 7: Disjoint neuron-partition upcycling preserves exact dense sum `y1 + y2 = yDense`. -/
theorem neuron_partition_sum_exact_parity (y1 y2 yDense : Nat)
    (hpart : y1 + y2 = yDense) :
    y2 + y1 = yDense := by
  omega

/-- Theorem 8: Active expert parameters per token (`k * P`) never exceed total upcycled parameters (`E * P`) for `k <= E`. -/
theorem upcycled_active_params_bounded (k E P : Nat) (hle : k ≤ E) :
    k * P ≤ E * P := by
  exact Nat.mul_le_mul_right P hle

/-- Theorem 9: Upcycling into `E >= 2` experts strictly expands total parameter capacity beyond the dense checkpoint (`P > 0`). -/
theorem upcycled_capacity_exceeds_dense (E P : Nat) (he : 2 ≤ E) (hp : 0 < P) :
    P < E * P := by
  have h1 : 1 * P < E * P := Nat.mul_lt_mul_of_pos_right (by omega) hp
  omega

/-- Theorem 10: Zero-sum quad perturbation `(w + d1) + (w - d1) + (w + d2) + (w - d2)` preserves exact mean `4 * w`. -/
theorem zero_sum_quad_preserves_mean (w d1 d2 : Int) :
    (w + d1) + (w - d1) + (w + d2) + (w - d2) = 4 * w := by
  omega

end MoeUpcyclingDenseToSparse
