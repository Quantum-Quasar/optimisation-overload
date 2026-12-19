/-!
# Machine-Checked Lean 4 Proofs for `subquad-blocksparse-crossover`
Pure Lean 4 core (`Init` only — ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s).

Formalizes 8 core theorems underlying `TC-RoPE-BlockFMM` and the WGMMA crossover analysis:
  1. `wgmma_aligned_flop_crossover`            — Exact WGMMA tile-aligned FLOP crossover `L* = c * (k * B)`
  2. `rope_envelope_pruning_soundness`         — Exactness of upper-bound block pruning (0 false skips)
  3. `hierarchical_two_level_pruning_soundness`— 2-level super-block pruning soundness (0 false skips across sub-blocks)
  4. `phase_invariant_envelope_upper_bound`    — Phase-invariant RoPE frequency-band + NoPE additive upper bound
  5. `unaligned_microblock_padding_waste`      — Exact WGMMA tile padding waste identity for `0 < b < W`
  6. `microblock_16x16_wgmma_waste_exact`      — Exact 15/16 (93.75%) WGMMA waste for 16x16 inside 64x64 tiles
  7. `subquadratic_dominance_past_crossover`   — Strict & monotonic subquadratic dominance for all `L > L*`
  8. `online_softmax_block_partition_exact`    — Exact additivity of active WGMMA blocks + far-field summary partition
-/

namespace SubquadBlocksparseCrossover

/-! ## Helper Definitions -/

def sumInt : List Int → Int
  | [] => 0
  | x :: xs => x + sumInt xs

def sumBandBounds : List (Int × Int) → Int
  | [] => 0
  | (q, r) :: rest => q * r + sumBandBounds rest

/-! ## Theorem 1: WGMMA Tile-Aligned FLOP Crossover `L* = c * (k * B)` -/

theorem wgmma_aligned_flop_crossover (L d k B c : Nat) (hL : 0 < L) (hd : 0 < d) :
    c * (k * B) * L * d < L * L * d ↔ c * (k * B) < L := by
  have hLd : 0 < L * d := Nat.mul_pos hL hd
  have h1 : c * (k * B) * L * d = (c * (k * B)) * (L * d) := by
    rw [Nat.mul_assoc (c * (k * B)) L d]
  have h2 : L * L * d = L * (L * d) := by
    rw [Nat.mul_assoc L L d]
  rw [h1, h2]
  constructor
  · intro h
    exact Nat.lt_of_mul_lt_mul_right h
  · intro h
    exact Nat.mul_lt_mul_of_pos_right h hLd

/-! ## Theorem 2: Exactness of Upper-Bound Block Pruning (Zero False Skips) -/

theorem rope_envelope_pruning_soundness {α : Type}
    (score : α → Int) (block : List α) (upperBound threshold : Int)
    (h_env : ∀ j ∈ block, score j ≤ upperBound)
    (h_prune : upperBound < threshold) :
    ∀ j ∈ block, score j < threshold := by
  intro j hj
  have h1 : score j ≤ upperBound := h_env j hj
  omega

/-! ## Theorem 3: 2-Level Hierarchical Super-Block Pruning Soundness -/

theorem hierarchical_two_level_pruning_soundness {α : Type}
    (score : α → Int) (blockUpper : List α → Int)
    (superBlock : List (List α)) (superUpper threshold : Int)
    (h_blk : ∀ b ∈ superBlock, ∀ j ∈ b, score j ≤ blockUpper b)
    (h_sup : ∀ b ∈ superBlock, blockUpper b ≤ superUpper)
    (h_prune : superUpper < threshold) :
    ∀ b ∈ superBlock, ∀ j ∈ b, score j < threshold := by
  intro b hb j hj
  have h1 : score j ≤ blockUpper b := h_blk b hb j hj
  have h2 : blockUpper b ≤ superUpper := h_sup b hb
  omega

/-! ## Theorem 4: Phase-Invariant RoPE Band + NoPE Envelope Upper Bound -/

theorem sum_band_scores_le_bounds (bandScores : List Int) (bandBounds : List (Int × Int))
    (h_len : bandScores.length = bandBounds.length)
    (h_le : ∀ i (hi : i < bandScores.length) (hi2 : i < bandBounds.length),
      bandScores[i] ≤ (bandBounds[i]).1 * (bandBounds[i]).2) :
    sumInt bandScores ≤ sumBandBounds bandBounds := by
  induction bandScores generalizing bandBounds with
  | nil =>
    cases bandBounds with
    | nil => simp [sumInt, sumBandBounds]
    | cons _ _ => simp at h_len
  | cons s ss ih =>
    cases bandBounds with
    | nil => simp at h_len
    | cons qr rest =>
      rcases qr with ⟨q, r⟩
      have h_head : s ≤ q * r := h_le 0 (by simp) (by simp)
      have h_tail_len : ss.length = rest.length := by
        simp at h_len
        exact h_len
      have h_tail_le : ∀ i (hi : i < ss.length) (hi2 : i < rest.length),
          ss[i] ≤ (rest[i]).1 * (rest[i]).2 := by
        intro i hi hi2
        exact h_le (i + 1) (by simp; omega) (by simp; omega)
      have h_tail := ih rest h_tail_len h_tail_le
      simp only [sumInt, sumBandBounds]
      omega

theorem phase_invariant_envelope_upper_bound
    (scoreNope centerNope qNopeNorm rNope : Int)
    (bandScores : List Int) (bandBounds : List (Int × Int))
    (h_nope : scoreNope ≤ centerNope + qNopeNorm * rNope)
    (h_len : bandScores.length = bandBounds.length)
    (h_bands : ∀ i (hi : i < bandScores.length) (hi2 : i < bandBounds.length),
      bandScores[i] ≤ (bandBounds[i]).1 * (bandBounds[i]).2) :
    scoreNope + sumInt bandScores ≤
      centerNope + qNopeNorm * rNope + sumBandBounds bandBounds := by
  have h_b := sum_band_scores_le_bounds bandScores bandBounds h_len h_bands
  omega

/-! ## Theorem 5: Unaligned Micro-Block WGMMA Padding Waste Lower Bound -/

theorem unaligned_microblock_padding_waste (W b : Nat) (h_lt : b < W) :
    b * b + (W - b) * (W + b) = W * W ∧ 0 < (W - b) * (W + b) := by
  have h_le : b ≤ W := Nat.le_of_lt h_lt
  have h_diff_pos : 0 < W - b := Nat.sub_pos_of_lt h_lt
  have h_sum_pos : 0 < W + b := by omega
  have h_waste_pos : 0 < (W - b) * (W + b) := Nat.mul_pos h_diff_pos h_sum_pos
  have h_eq : b * b + (W - b) * (W + b) = W * W := by
    have h1 : (W - b) * (W + b) = (W - b) * W + (W - b) * b := Nat.mul_add (W - b) W b
    have h2 : (W - b) * W + b * W = W * W := by
      rw [← Nat.add_mul, Nat.sub_add_cancel h_le]
    have h3 : b * (W - b) + b * b = b * W := by
      rw [← Nat.mul_add, Nat.sub_add_cancel h_le]
    have h4 : (W - b) * b = b * (W - b) := Nat.mul_comm (W - b) b
    omega
  exact ⟨h_eq, h_waste_pos⟩

/-! ## Theorem 6: Exact 15/16 (93.75%) WGMMA Padding Waste for 16x16 Micro-Blocks -/

theorem microblock_16x16_wgmma_waste_exact :
    16 * (16 * 16) = 64 * 64 ∧ 64 * 64 - 16 * 16 = 15 * (16 * 16) := by
  decide

/-! ## Theorem 7: Strict & Monotonic Subquadratic Complexity Dominance Past `L*` -/

theorem subquadratic_dominance_past_crossover (L_star L1 L2 : Nat)
    (h1 : L_star < L1) (h12 : L1 ≤ L2) :
    L_star * L1 < L1 * L1 ∧ (L1 - L_star) * L1 ≤ (L2 - L_star) * L2 := by
  have hL1_pos : 0 < L1 := by omega
  have h_strict : L_star * L1 < L1 * L1 := Nat.mul_lt_mul_of_pos_right h1 hL1_pos
  have h_sub : L1 - L_star ≤ L2 - L_star := Nat.sub_le_sub_right h12 L_star
  have h_mono : (L1 - L_star) * L1 ≤ (L2 - L_star) * L2 :=
    Nat.mul_le_mul h_sub h12
  exact ⟨h_strict, h_mono⟩

/-! ## Theorem 8: Exact Partition Additivity for Fused Online-Softmax Active + Far-Field Blocks -/

theorem online_softmax_block_partition_exact {α : Type}
    (isActive : α → Bool) (contrib : α → Int) (blocks : List α) :
    sumInt (blocks.map contrib) =
      sumInt ((blocks.filter isActive).map contrib) +
      sumInt ((blocks.filter (fun b => !isActive b)).map contrib) := by
  induction blocks with
  | nil =>
    simp [sumInt]
  | cons b rest ih =>
    cases h : isActive b
    · simp only [List.map_cons, sumInt, List.filter_cons, h, Bool.not_false,
                 Bool.false_eq_true, ↓reduceIte]
      rw [ih]
      omega
    · simp only [List.map_cons, sumInt, List.filter_cons, h, Bool.not_true,
                 Bool.false_eq_true, ↓reduceIte]
      rw [ih]
      omega

end SubquadBlocksparseCrossover
