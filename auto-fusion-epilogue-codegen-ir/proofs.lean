/-!
# Formal Proofs: Algebraic Epilogue-Fusion IR (GEMM + Bias + Act + RMSNorm + FP8-Quant)
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace AutoFusionEpilogueIR

/-- Intermediate HBM bytes for `k` materialized epilogue stages (each write + read = 2 * elemBytes). -/
def intermediateBytes (k elemBytes : Nat) : Nat := 2 * k * elemBytes

/-- Total HBM bytes = base I/O + intermediate round-trips. -/
def totalHbmBytes (base k elemBytes : Nat) : Nat := base + intermediateBytes k elemBytes

/-- Theorem 1: Full algebraic fusion (k = 0) yields strictly zero intermediate HBM bytes. -/
theorem fused_zero_intermediate_bytes (elemBytes : Nat) :
    intermediateBytes 0 elemBytes = 0 := by
  unfold intermediateBytes
  omega

/-- Theorem 2: Full algebraic fusion achieves exact base HBM traffic (0 overhead). -/
theorem fused_equals_base_hbm (base elemBytes : Nat) :
    totalHbmBytes base 0 elemBytes = base := by
  unfold totalHbmBytes intermediateBytes
  omega

/-- Theorem 3: Unfused 4-stage epilogue incurs 8x intermediate tensor traffic (4 writes + 4 reads). -/
theorem unfused_four_stage_traffic (elemBytes : Nat) :
    intermediateBytes 4 elemBytes = 8 * elemBytes := by
  unfold intermediateBytes
  omega

/-- Theorem 4: Pointwise-only fusion (breaking at RMSNorm & FP8Quant, k = 2) still incurs 4x tensor traffic. -/
theorem pointwise_only_still_incurs_4x (elemBytes : Nat) :
    intermediateBytes 2 elemBytes = 4 * elemBytes := by
  unfold intermediateBytes
  omega

/-- Theorem 5: Full fusion strictly reduces HBM traffic whenever k >= 1 and elemBytes > 0. -/
theorem fusion_strictly_reduces_hbm (base k elemBytes : Nat) (hk : 0 < k) (he : 0 < elemBytes) :
    totalHbmBytes base 0 elemBytes < totalHbmBytes base k elemBytes := by
  unfold totalHbmBytes intermediateBytes
  have h1 : 0 < 2 * k * elemBytes := Nat.mul_pos (Nat.mul_pos (by omega) hk) he
  omega

/-- Theorem 6: Epilogue-only traffic reduction for FP16 intermediates (2B) vs FP8 output (1B)
    is strictly >= 17x on the tensor term (`1 + 16 = 17` bytes/elem vs `1` byte/elem). -/
theorem epilogue_fp16_to_fp8_17x_reduction (mn : Nat) :
    mn + intermediateBytes 4 (2 * mn) = 17 * mn := by
  unfold intermediateBytes
  omega

/-- Theorem 7: Pointwise-only fusion (k = 2, FP16) still transfers 9x the FP8 output tensor bytes. -/
theorem pointwise_only_fp16_to_fp8_9x_overhead (mn : Nat) :
    mn + intermediateBytes 2 (2 * mn) = 9 * mn := by
  unfold intermediateBytes
  omega

/-- Theorem 8: Algebraic scale absorption associativity over exact integers `(x * s1) * s2 = x * (s1 * s2)`. -/
theorem scale_absorption_assoc (x s1 s2 : Int) :
    (x * s1) * s2 = x * (s1 * s2) := by
  exact Int.mul_assoc x s1 s2

/-- Theorem 9: Naive full-row register fusion (`48 + N / 32`) exceeds SM90's 255-reg/thread cap at N = 8192. -/
theorem full_row_reg_spill_at_8192 :
    48 + 8192 / 32 > 255 ∧ 48 + 4096 / 32 ≤ 255 := by
  omega

/-- Theorem 10: Eliminating k intermediate HBM round-trips monotonically improves HBM traffic with k. -/
theorem intermediate_bytes_monotone (k1 k2 elemBytes : Nat) (h : k1 ≤ k2) :
    intermediateBytes k1 elemBytes ≤ intermediateBytes k2 elemBytes := by
  unfold intermediateBytes
  exact Nat.mul_le_mul_right elemBytes (Nat.mul_le_mul_left 2 h)

end AutoFusionEpilogueIR
