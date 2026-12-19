/-
Machine-checked Lean 4.36.0 core (`Init`) proofs for `zkml-snark-quantized-inference/`.
Zero external dependencies, zero `sorry`, zero custom axioms.

Theorems proved (10 theorems):
  1. `lasso_two_limb_strict_table_reduction`
  2. `lasso_16bit_exact_128x_table_reduction`
  3. `lasso_24bit_three_limb_21845x_reduction`
  4. `limb_reconstruction_exact_div_mod`
  5. `fixed_point_linear_homomorphism`
  6. `fixed_point_mul_double_scale`
  7. `f1_bit_decomp_gate_dominance`
  8. `f2_monolithic_16bit_64x_waste_on_1024_acts`
  9. `quantization_resolution_doubles_per_bit`
 10. `pareto_dominance_transitivity`
-/

namespace ZkmlSnarkQuantizedInference

/-- Theorem 1: For any limb width w >= 2, 2-limb Lasso table size 2 * 2^w < 2^(2*w). -/
theorem lasso_two_limb_strict_table_reduction (w : Nat) (hw : w >= 2) :
    2 * (2 ^ w) < 2 ^ (2 * w) := by
  have hpow : 2 ^ (2 * w) = (2 ^ w) * (2 ^ w) := by
    have h2w : 2 * w = w + w := by omega
    rw [h2w, Nat.pow_add]
  rw [hpow]
  have hgt : 2 < 2 ^ w := by
    have h4 : 2 ^ 2 <= 2 ^ w := Nat.pow_le_pow_right (by omega) hw
    omega
  have hpos : 2 ^ w > 0 := Nat.pow_pos (by omega)
  exact Nat.mul_lt_mul_of_pos_right hgt hpos

/-- Theorem 2: Concrete 16-bit Lasso certificate (w = 8, c = 2): exact 128x table reduction. -/
theorem lasso_16bit_exact_128x_table_reduction :
    128 * (2 * (2 ^ 8)) = 2 ^ 16 := by
  decide

/-- Theorem 3: Concrete 24-bit 3-limb Lasso certificate (w = 8, c = 3): >21,845x table reduction. -/
theorem lasso_24bit_three_limb_21845x_reduction :
    21845 * (3 * (2 ^ 8)) < 2 ^ 24 := by
  decide

/-- Theorem 4: Exact base-B limb reconstruction for x = x_hi * B + x_lo with x_lo < B. -/
theorem limb_reconstruction_exact_div_mod (x_hi x_lo B : Nat) (hlo : x_lo < B) :
    (x_hi * B + x_lo) / B = x_hi ∧ (x_hi * B + x_lo) % B = x_lo := by
  have hB : B > 0 := by omega
  constructor
  · rw [Nat.mul_comm x_hi B, Nat.mul_add_div hB, Nat.div_eq_of_lt hlo, Nat.add_zero]
  · rw [Nat.mul_comm x_hi B, Nat.mul_add_mod, Nat.mod_eq_of_lt hlo]

/-- Theorem 5: Fixed-point linear homomorphism: (a * S) + (b * S) = (a + b) * S. -/
theorem fixed_point_linear_homomorphism (a b S : Int) :
    a * S + b * S = (a + b) * S := by
  rw [Int.add_mul]

/-- Theorem 6: Fixed-point multiplication doubles scale: (a * S) * (b * S) = (a * b) * (S * S). -/
theorem fixed_point_mul_double_scale (a b S : Int) :
    (a * S) * (b * S) = (a * b) * (S * S) := by
  calc (a * S) * (b * S)
      = a * (S * (b * S)) := by rw [Int.mul_assoc]
    _ = a * ((b * S) * S) := by rw [Int.mul_comm S (b * S)]
    _ = a * (b * (S * S)) := by rw [Int.mul_assoc]
    _ = (a * b) * (S * S) := by rw [Int.mul_assoc]

/-- Theorem 7: Dead End F1 — bit-decomposition gates (2*b + 1)*N strictly exceed c-limb lookup gates (c + 1)*N
    whenever c < 2*b and N >= 1. -/
theorem f1_bit_decomp_gate_dominance (b c N : Nat) (hc : c < 2 * b) (hN : N >= 1) :
    (c + 1) * N < (2 * b + 1) * N := by
  exact Nat.mul_lt_mul_of_pos_right (by omega) (by omega)

/-- Theorem 8: Dead End F2 — monolithic 16-bit table wastes 64x rows on a 1024-activation layer. -/
theorem f2_monolithic_16bit_64x_waste_on_1024_acts :
    2 ^ 16 = 64 * 1024 := by
  decide

/-- Theorem 9: Adding 1 quantization bit strictly doubles fixed-point scale resolution: 2^(b+1) = 2 * 2^b. -/
theorem quantization_resolution_doubles_per_bit (b : Nat) :
    2 ^ (b + 1) = 2 * (2 ^ b) := by
  rw [Nat.pow_succ, Nat.mul_comm]

/-- Theorem 10: Exact Pareto dominance transitivity on (prover_cost, quant_error) pairs. -/
theorem pareto_dominance_transitivity (c1 e1 c2 e2 c3 e3 : Nat)
    (h12 : c1 <= c2 ∧ e1 <= e2) (h23 : c2 <= c3 ∧ e2 <= e3) :
    c1 <= c3 ∧ e1 <= e3 := by
  omega

end ZkmlSnarkQuantizedInference
