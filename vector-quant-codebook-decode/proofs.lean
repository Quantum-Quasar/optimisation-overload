/-!
Machine-checked pure Lean 4 (`Init`-only) formal verification for
`vector-quant-codebook-decode` (Wave 20).

Zero `import Mathlib`, zero `sorry`, zero custom `axiom`s.
Verifies:
  1. Codebook table exponential doubling in index bitwidth (`codebook_size_exponential_doubling`)
  2. Codebook table monotonicity in index bitwidth (`codebook_size_monotone`)
  3. E8P 8-bit dual codebook fits strictly inside 32 KB L1d & 64 KB SMEM (`e8p_8bit_fits_l1d_and_smem`)
  4. 12-bit codebook breaks 32 KB L1d residency (`codebook_12bit_breaks_l1d`)
  5. AQLM 2x16-bit codebook overflows 64 KB SMEM by 32x (`codebook_16bit_breaks_smem_and_l1d`)
  6. General SRAM/L1d residency feasibility bound (`sram_residency_feasibility_bound`)
  7. Bits-per-weight compression ratio: 8x vs FP16 and 2x vs INT4 (`compression_ratio_vs_fp16_and_int4`)
  8. Arithmetic intensity scaling with batch size B (`arithmetic_intensity_monotone_in_batch`)
  9. Batch roofline crossover: SRAM-resident VQ beats INT4 below B* (`batch_roofline_vq_wins_small_B`)
 10. Batch roofline inversion: INT4 beats pure VQ above B* (`batch_roofline_int4_wins_large_B`)
 11. Batch-aware hybrid fallback dominates both pure VQ and INT4 (`hybrid_fallback_dominates_both`)
-/

namespace VectorQuantCodebookDecode

/-! ### 1. Codebook Table Exponential Growth & L1d/SMEM Residency Bounds -/

/-- Exact codebook table footprint in bytes: `2^{b_c} * d_g * elem_bytes`. -/
def codebookBytes (b_c d_g elem_bytes : Nat) : Nat :=
  (2 ^ b_c) * d_g * elem_bytes

/-- Theorem 1: Increasing codebook index bitwidth by 1 bit exactly doubles table bytes. -/
theorem codebook_size_exponential_doubling (b_c d_g elem_bytes : Nat) :
    codebookBytes (b_c + 1) d_g elem_bytes = 2 * codebookBytes b_c d_g elem_bytes := by
  unfold codebookBytes
  have hpow : 2 ^ (b_c + 1) = 2 ^ b_c * 2 := Nat.pow_succ 2 b_c
  rw [hpow]
  have h1 : 2 ^ b_c * 2 = 2 * 2 ^ b_c := Nat.mul_comm (2 ^ b_c) 2
  rw [h1]
  rw [Nat.mul_assoc 2 (2 ^ b_c) d_g, Nat.mul_assoc 2 ((2 ^ b_c) * d_g) elem_bytes]

/-- Helper lemma: `2^b1 ≤ 2^b2` for `b1 ≤ b2`. -/
theorem pow2_monotone (b1 b2 : Nat) (h : b1 ≤ b2) : 2 ^ b1 ≤ 2 ^ b2 := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step m _ ih =>
    have hs : 2 ^ (m + 1) = 2 ^ m * 2 := Nat.pow_succ 2 m
    omega

/-- Theorem 2: Codebook footprint is monotonically non-decreasing in index bitwidth `b_c`. -/
theorem codebook_size_monotone (b1 b2 d_g elem_bytes : Nat) (h : b1 ≤ b2) :
    codebookBytes b1 d_g elem_bytes ≤ codebookBytes b2 d_g elem_bytes := by
  unfold codebookBytes
  have hp : 2 ^ b1 ≤ 2 ^ b2 := pow2_monotone b1 b2 h
  have h1 : 2 ^ b1 * d_g ≤ 2 ^ b2 * d_g := Nat.mul_le_mul_right d_g hp
  exact Nat.mul_le_mul_right elem_bytes h1

/-- Theorem 3: Dual 8-bit E8P codebook (`d_g = 8`, FP16 `elem_bytes = 2`) occupies
8192 bytes (8 KB), fitting strictly inside both 32 KB L1d and 64 KB SMEM. -/
theorem e8p_8bit_fits_l1d_and_smem :
    2 * codebookBytes 8 8 2 = 8192 ∧
    2 * codebookBytes 8 8 2 ≤ 32768 ∧
    2 * codebookBytes 8 8 2 ≤ 65536 := by
  decide

/-- Theorem 4: Exact L1d `breaks_at` threshold: any `b_c ≥ 12` (`d_g = 8`, FP16)
strictly exceeds 32 KB L1d (`codebookBytes 12 8 2 = 65536 > 32768`). -/
theorem codebook_12bit_breaks_l1d (b_c : Nat) (h : 12 ≤ b_c) :
    codebookBytes b_c 8 2 > 32768 := by
  have hm : codebookBytes 12 8 2 ≤ codebookBytes b_c 8 2 := codebook_size_monotone 12 b_c 8 2 h
  have h12 : codebookBytes 12 8 2 = 65536 := by decide
  omega

/-- Theorem 5: AQLM 2x16-bit (`d_g = 8`, FP16) requires 2,097,152 bytes (2048 KB),
exceeding 64 KB SMEM by 32x and 32 KB L1d by 64x. -/
theorem codebook_16bit_breaks_smem_and_l1d :
    2 * codebookBytes 16 8 2 = 2097152 ∧
    2 * codebookBytes 16 8 2 = 32 * 65536 ∧
    2 * codebookBytes 16 8 2 = 64 * 32768 := by
  decide

/-- Theorem 6: General SRAM/L1d residency feasibility monotonicity: if `num_cb` codebooks
of bitwidth `b_c` fit in `cap`, any smaller bitwidth `b' ≤ b_c` also fits. -/
theorem sram_residency_feasibility_bound
    (num_cb b' b_c d_g elem_bytes cap : Nat)
    (hb : b' ≤ b_c)
    (hfit : num_cb * codebookBytes b_c d_g elem_bytes ≤ cap) :
    num_cb * codebookBytes b' d_g elem_bytes ≤ cap := by
  have hm := codebook_size_monotone b' b_c d_g elem_bytes hb
  have hmul := Nat.mul_le_mul_left num_cb hm
  exact Nat.le_trans hmul hfit

/-! ### 2. Bits-per-Weight Compression Ratio & Arithmetic Intensity -/

/-- Total weight storage in bits for `num_weights` at `bpw` bits per weight. -/
def weightBits (num_weights bpw : Nat) : Nat :=
  num_weights * bpw

/-- Theorem 7: 2-bit VQ achieves exact 8x weight-memory compression vs FP16 (16 bpw)
and exact 2x compression vs scalar INT4 (4 bpw). -/
theorem compression_ratio_vs_fp16_and_int4 (num_weights : Nat) :
    8 * weightBits num_weights 2 = weightBits num_weights 16 ∧
    2 * weightBits num_weights 2 = weightBits num_weights 4 := by
  unfold weightBits
  omega

/-- Theorem 8: Operational FLOPs `2 * B * W` grow linearly with batch size `B`,
so arithmetic intensity increases monotonically with `B`. -/
theorem arithmetic_intensity_monotone_in_batch (B1 B2 W : Nat) (h : B1 ≤ B2) :
    2 * B1 * W ≤ 2 * B2 * W := by
  have h1 : 2 * B1 ≤ 2 * B2 := by omega
  exact Nat.mul_le_mul_right W h1

/-! ### 3. Batch-Size Roofline Crossover B* & Hybrid Fallback Dominance -/

/-- Roofline step latency: `max T_mem (B * c_comp)` where `T_mem` is weight-read time
and `c_comp` is per-batch compute/dequantization time. -/
def rooflineLatency (t_mem c_comp B : Nat) : Nat :=
  max t_mem (B * c_comp)

/-- Theorem 9: Below the batch crossover (`B * c_vq < t_mem_int4` with `t_mem_vq < t_mem_int4`),
SRAM-resident 2-bit VQ strictly beats scalar W4A16 INT4. -/
theorem batch_roofline_vq_wins_small_B
    (t_mem_vq t_mem_int4 c_vq c_int4 B : Nat)
    (hmem : t_mem_vq < t_mem_int4)
    (hsmall : B * c_vq < t_mem_int4) :
    rooflineLatency t_mem_vq c_vq B < rooflineLatency t_mem_int4 c_int4 B := by
  unfold rooflineLatency
  omega

/-- Theorem 10: Above the batch crossover (`B * c_vq > t_mem_int4` and `c_int4 < c_vq` for `B ≥ 1`),
W4A16 INT4 strictly beats pure VQ (proving the large-batch VQ compute-wall inversion). -/
theorem batch_roofline_int4_wins_large_B
    (t_mem_vq t_mem_int4 c_vq c_int4 B : Nat)
    (hB : B ≥ 1)
    (hcomp : c_int4 < c_vq)
    (hlarge : t_mem_int4 < B * c_vq) :
    rooflineLatency t_mem_int4 c_int4 B < rooflineLatency t_mem_vq c_vq B := by
  unfold rooflineLatency
  have hmul : B * c_int4 < B * c_vq := Nat.mul_lt_mul_of_pos_left hcomp (by omega)
  omega

/-- Theorem 11: Batch-aware hybrid fallback `min (T_vq B) (T_int4 B)` weakly dominates
both pure VQ and W4A16 across every batch size `B`. -/
theorem hybrid_fallback_dominates_both
    (t_mem_vq t_mem_int4 c_vq c_int4 B : Nat) :
    min (rooflineLatency t_mem_vq c_vq B) (rooflineLatency t_mem_int4 c_int4 B) ≤
      rooflineLatency t_mem_vq c_vq B ∧
    min (rooflineLatency t_mem_vq c_vq B) (rooflineLatency t_mem_int4 c_int4 B) ≤
      rooflineLatency t_mem_int4 c_int4 B := by
  exact ⟨Nat.min_le_left _ _, Nat.min_le_right _ _⟩

end VectorQuantCodebookDecode
