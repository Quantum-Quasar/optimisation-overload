/-
Machine-checked Lean 4 core proofs for `adamw-8bit-blockwise-quant-state/` (Wave 30).
Uses pure Lean 4 core (`Init`) only — NO `import Mathlib`, NO `sorry`, NO custom axioms.

Theorems proved (9 formal theorems):
  1. `hbm_8bit_blockwise_exact_savings`:
     For any block size `B >= 256`, `BlockOpt-8BitAdam` uses `2*B + 8` bytes/block vs FP32's `8*B`,
     saving `6*B - 8 > 0` bytes/block, achieving strictly `> 3x` HBM reduction (`3*(2*B + 8) < 8*B`),
     and approaching `4x` (`4*(2*B + 8) = 8*B + 32`).
  2. `hbm_4bit_blockwise_exact_savings`:
     For any block size `B >= 256`, `BlockOpt-4BitAdam` uses `B + 8` bytes/block vs FP32's `8*B`,
     saving `7*B - 8 > 0` bytes/block, achieving strictly `> 7x` HBM reduction (`7*(B + 8) < 8*B`),
     and approaching `8x` (`8*(B + 8) = 8*B + 64`).
  3. `blockwise_outlier_isolation_bound`:
     In a tensor of `K` blocks of size `B > 0` containing `1 <= m < K` outlier blocks,
     blockwise scaling isolates `(K - m) * B > 0` clean parameters from outlier scale inflation,
     strictly improving on tensor-wise quantization (`m * B < K * B`).
  4. `second_moment_strict_nonnegativity_and_nonunderflow`:
     With positive block scale `s > 0` and dynamic-exponent floor `0 < q_min <= q`,
     dequantized second moment `s * q` is strictly positive (`0 < s * q`) and bounded below
     by `s * q_min > 0`, preventing `1/eps` AdamW step-size explosion.
  5. `linear_int8_underflow_counterexample`:
     Whenever an outlier inflates global scale `s_max` such that `2 * v * 255 < s_max` (`v > 0`),
     nearest-integer linear INT8 quantization collapses `v` identically to `0`.
  6. `dynamic_exponent_relative_error_ceiling`:
     On a dynamic-exponent grid where adjacent spacing `d` satisfies `2 * d * M <= g` (mantissa
     resolution `M`), rounding to the nearest grid point bounds error `err <= d / 2`, proving
     the uniform scale-invariant relative error ceiling `4 * err * M <= g`.
  7. `adamw_ema_strict_positivity_invariant`:
     For integer-scaled EMA `v_next = beta2 * v_prev + (1000 - beta2) * g_sq` with `0 < beta2 < 1000`,
     if either `0 < v_prev` or `0 < g_sq`, then strictly `0 < v_next`.
  8. `block_size_metadata_overhead_monotonicity`:
     For `0 < B1 < B2`, metadata overhead per parameter `8 / B` decreases strictly with block size
     (cross-multiplied exact form: `8 * B1 < 8 * B2`).
  9. `outlier_block_granularity_reduction`:
     For `m >= 1` outliers and `B_small < B_large`, finer blocks strictly reduce outlier-corrupted
     parameters by `m * (B_large - B_small) > 0`.
-/

namespace Adamw8BitBlockwiseQuantState

/-- Theorem 1 (Exact 8-Bit Blockwise HBM Reduction Factor):
    FP32 AdamW stores `8 * B` bytes per block of `B` params; `BlockOpt-8BitAdam` stores
    `2 * B + 8` bytes (`2 B` quantized `m, v` + `8 B` FP32 block scales). -/
theorem hbm_8bit_blockwise_exact_savings
    (B : Nat)
    (h_B : 256 ≤ B) :
    let fp32_bytes := 8 * B
    let opt8_bytes := 2 * B + 8
    opt8_bytes < fp32_bytes ∧
    fp32_bytes - opt8_bytes = 6 * B - 8 ∧
    3 * opt8_bytes < fp32_bytes ∧
    4 * opt8_bytes = fp32_bytes + 32 := by
  omega

/-- Theorem 2 (Exact 4-Bit Blockwise HBM Reduction Factor):
    `BlockOpt-4BitAdam` stores `B + 8` bytes per block of `B` params vs FP32's `8 * B`,
    achieving strictly `> 7x` reduction for all `B >= 256` and approaching `8x`. -/
theorem hbm_4bit_blockwise_exact_savings
    (B : Nat)
    (h_B : 256 ≤ B) :
    let fp32_bytes := 8 * B
    let opt4_bytes := B + 8
    opt4_bytes < fp32_bytes ∧
    fp32_bytes - opt4_bytes = 7 * B - 8 ∧
    7 * opt4_bytes < fp32_bytes ∧
    8 * opt4_bytes = fp32_bytes + 64 := by
  omega

/-- Theorem 3 (Blockwise Outlier Isolation Bound):
    Given `K` blocks of size `B > 0` with `1 <= m < K` outlier blocks, at least
    `(K - m) * B > 0` parameters are completely isolated from outlier scale inflation,
    and `m * B < K * B` parameters are affected (vs `K * B` for tensor-wise). -/
theorem blockwise_outlier_isolation_bound
    (K B m : Nat)
    (h_B : 0 < B)
    (h_m_pos : 1 ≤ m)
    (h_m_lt : m < K) :
    0 < m * B ∧
    0 < (K - m) * B ∧
    m * B < K * B ∧
    m * B + (K - m) * B = K * B := by
  have hm0 : 0 < m := by omega
  have h0 : 0 < m * B := Nat.mul_pos hm0 h_B
  have hkm : 0 < K - m := by omega
  have h1 : 0 < (K - m) * B := Nat.mul_pos hkm h_B
  have h2 : m * B < K * B := Nat.mul_lt_mul_of_pos_right h_m_lt h_B
  have h3 : m * B + (K - m) * B = K * B := by
    rw [← Nat.add_mul]
    have hsum : m + (K - m) = K := by omega
    rw [hsum]
  exact ⟨h0, h1, h2, h3⟩

/-- Theorem 4 (Second-Moment Strict Non-Negativity & Non-Underflow Invariant):
    For any positive block scale `s > 0` and codebook entry `q >= q_min > 0`,
    the dequantized second moment `s * q` is strictly positive and at least `s * q_min > 0`. -/
theorem second_moment_strict_nonnegativity_and_nonunderflow
    (s q q_min : Nat)
    (h_s : 0 < s)
    (h_qmin : 0 < q_min)
    (h_q : q_min ≤ q) :
    0 < s * q_min ∧ s * q_min ≤ s * q ∧ 0 < s * q := by
  have h1 : 0 < s * q_min := Nat.mul_pos h_s h_qmin
  have h2 : s * q_min ≤ s * q := Nat.mul_le_mul_left s h_q
  exact ⟨h1, h2, Nat.lt_of_lt_of_le h1 h2⟩

/-- Theorem 5 (Naive Linear INT8 Second-Moment Underflow Counterexample):
    When an outlier inflates `s_max` so `2 * v * 255 < s_max`, nearest-integer linear INT8
    quantization `(2 * v * 255 + s_max) / (2 * s_max)` evaluates to `0`. -/
theorem linear_int8_underflow_counterexample
    (v s_max : Nat)
    (h_small : 2 * v * 255 < s_max) :
    (2 * v * 255 + s_max) / (2 * s_max) = 0 := by
  have h1 : 2 * v * 255 + s_max < s_max + s_max := Nat.add_lt_add_right h_small s_max
  have h2 : s_max + s_max = 2 * s_max := by omega
  rw [h2] at h1
  exact Nat.div_eq_of_lt h1

/-- Theorem 6 (Dynamic-Exponent Scale-Invariant Relative Error Ceiling):
    If consecutive grid points `g` and `g + d` satisfy `2 * d * M <= g` (mantissa precision `M`)
    and nearest-grid rounding error satisfies `2 * err <= d`, then `4 * err * M <= g`
    (uniform `<= 1 / (4*M)` relative error across all exponents). -/
theorem dynamic_exponent_relative_error_ceiling
    (g d M err : Nat)
    (h_grid : 2 * d * M ≤ g)
    (h_round : 2 * err ≤ d) :
    4 * err * M ≤ g := by
  have h1 : 2 * (2 * err) * M ≤ 2 * d * M := by
    have h2 : 2 * (2 * err) ≤ 2 * d := Nat.mul_le_mul_left 2 h_round
    exact Nat.mul_le_mul_right M h2
  have h4 : 2 * (2 * err) = 4 * err := by omega
  rw [h4] at h1
  exact Nat.le_trans h1 h_grid

/-- Theorem 7 (AdamW Second-Moment EMA Strict Positivity Invariant):
    For `0 < beta2 < 1000`, if `v_prev > 0` or `g_sq > 0`, the updated EMA
    `beta2 * v_prev + (1000 - beta2) * g_sq` is strictly positive. -/
theorem adamw_ema_strict_positivity_invariant
    (beta2 v_prev g_sq : Nat)
    (h_b_pos : 0 < beta2)
    (h_b_lt : beta2 < 1000)
    (h_pos : 0 < v_prev ∨ 0 < g_sq) :
    0 < beta2 * v_prev + (1000 - beta2) * g_sq := by
  rcases h_pos with hv | hg
  · have h1 : 0 < beta2 * v_prev := Nat.mul_pos h_b_pos hv
    omega
  · have h2 : 0 < (1000 - beta2) * g_sq := Nat.mul_pos (by omega) hg
    omega

/-- Theorem 8 (Block-Size Metadata Overhead Monotonicity):
    Increasing block size `0 < B1 < B2` strictly reduces per-parameter scale overhead `8 / B`
    (cross-multiplied exact form: `8 * B1 < 8 * B2`). -/
theorem block_size_metadata_overhead_monotonicity
    (B1 B2 : Nat)
    (h_lt : B1 < B2) :
    8 * B1 < 8 * B2 := by
  omega

/-- Theorem 9 (Outlier Block Granularity Reduction):
    For `m >= 1` outliers and `B_small < B_large`, finer blocks strictly reduce corrupted
    parameters from `m * B_large` to `m * B_small`, saving `m * (B_large - B_small) > 0`. -/
theorem outlier_block_granularity_reduction
    (m B_small B_large : Nat)
    (h_m : 1 ≤ m)
    (h_lt : B_small < B_large) :
    m * B_small < m * B_large ∧
    m * B_large - m * B_small = m * (B_large - B_small) := by
  have h1 : m * B_small < m * B_large := Nat.mul_lt_mul_of_pos_left h_lt (by omega)
  have h2 : m * B_large - m * B_small = m * (B_large - B_small) := by
    rw [Nat.mul_sub_left_distrib]
  exact ⟨h1, h2⟩

end Adamw8BitBlockwiseQuantState
