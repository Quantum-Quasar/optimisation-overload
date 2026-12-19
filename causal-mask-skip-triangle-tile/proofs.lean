/-!
# Formal Proofs: Upper-Triangular Causal-Mask Block Skipping & Symmetric SM Load Balancing
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace CausalMaskSkipTriangleTile

/-- Total tiles in a dense `T x T` attention tile grid. -/
def denseTiles (T : Nat) : Nat := T * T

/-- Active lower-triangular + diagonal tiles in a causal `T x T` tile grid: `T * (T + 1) / 2`. -/
def activeCausalTiles (T : Nat) : Nat := (T * (T + 1)) / 2

/-- Skipped strictly upper-triangular tiles: `T * (T - 1) / 2`. -/
def skippedUpperTiles (T : Nat) : Nat := (T * (T - 1)) / 2

/-- Active KV tiles processed by query row `i` (0-indexed: `i + 1` tiles). -/
def rowTiles (i : Nat) : Nat := i + 1

/-- Theorem 1: Gauss identity — `2 * activeCausalTiles T = T * (T + 1)` for all `T`. -/
theorem gauss_active_causal_tiles (T : Nat) :
    2 * activeCausalTiles T = T * (T + 1) := by
  unfold activeCausalTiles
  have hEven : (T * (T + 1)) % 2 = 0 := by
    rcases Nat.mod_two_eq_zero_or_one T with h | h
    · rw [Nat.mul_mod, h]; simp
    · have : (T + 1) % 2 = 0 := by omega
      rw [Nat.mul_mod, this]; simp
  omega

/-- Theorem 2: Exact tile partition — active causal tiles + skipped upper tiles = `T * T` for `T >= 1`. -/
theorem causal_plus_skipped_eq_dense (T : Nat) (hT : 1 ≤ T) :
    activeCausalTiles T + skippedUpperTiles T = denseTiles T := by
  unfold activeCausalTiles skippedUpperTiles denseTiles
  have h1 : (T * (T + 1)) % 2 = 0 := by
    rcases Nat.mod_two_eq_zero_or_one T with h | h
    · rw [Nat.mul_mod, h]; simp
    · have : (T + 1) % 2 = 0 := by omega
      rw [Nat.mul_mod, this]; simp
  have h2 : (T * (T - 1)) % 2 = 0 := by
    rcases Nat.mod_two_eq_zero_or_one T with h | h
    · rw [Nat.mul_mod, h]; simp
    · have : (T - 1) % 2 = 0 := by omega
      rw [Nat.mul_mod, this]; simp
  have hsum : T * (T + 1) + T * (T - 1) = 2 * (T * T) := by
    have hmul1 : T * (T + 1) = T * T + T := by
      rw [Nat.mul_add, Nat.mul_one]
    have hmul2 : T * (T - 1) + T = T * T := by
      have : (T - 1) + 1 = T := by omega
      calc T * (T - 1) + T = T * (T - 1) + T * 1 := by simp
        _ = T * ((T - 1) + 1) := (Nat.mul_add T (T - 1) 1).symm
        _ = T * T := by rw [this]
    omega
  omega

/-- Theorem 3: Symmetric Pair Folding — pairing row `i` with complementary row `T - 1 - i`
    yields exact constant tile count `T + 1` independent of `i`! -/
theorem symmetric_pair_folding_constant_work (T i : Nat) (hi : i < T) :
    rowTiles i + rowTiles (T - 1 - i) = T + 1 := by
  unfold rowTiles
  omega

/-- Theorem 4: When `T = 2 * k * S`, every SM receives exact `k` symmetric pairs of cost `T + 1`,
    giving exact `1.00x` load balance across all `S` SMs. -/
theorem pair_folding_exact_balance_total (k S T : Nat) (hT : T = 2 * k * S) :
    S * (k * (T + 1)) = activeCausalTiles T := by
  have hG := gauss_active_causal_tiles T
  have hEq : 2 * (S * (k * (T + 1))) = T * (T + 1) := by
    have hsk : 2 * (S * k) = T := by
      rw [hT, Nat.mul_comm S k, Nat.mul_assoc]
    calc 2 * (S * (k * (T + 1)))
        = 2 * ((S * k) * (T + 1)) := by rw [Nat.mul_assoc S k (T + 1)]
      _ = (2 * (S * k)) * (T + 1) := by rw [Nat.mul_assoc 2 (S * k) (T + 1)]
      _ = T * (T + 1) := by rw [hsk]
  omega

/-- Theorem 5: At `T = 1024` (64K context, B=64), causal skipping eliminates `523,776` upper tiles
    out of `1,048,576` (`> 49.9%` exact FLOP savings). -/
theorem causal_skip_64k_saves_over_49_9_pct :
    skippedUpperTiles 1024 = 523776 ∧
    523776 * 1000 > 499 * denseTiles 1024 := by
  decide

/-- Theorem 6: Strictly lower-triangular tiles (`T * (T - 1) / 2`) are > 99.8% of all active causal
    tiles at `T = 1024` (confirming Dead End D3 wastes mask predicates on >99.8% of active tiles). -/
theorem lower_unmasked_tiles_exceed_99_8_pct_at_1024 :
    skippedUpperTiles 1024 * 1000 > 998 * activeCausalTiles 1024 := by
  decide

/-- Theorem 7: Dead End D2 (Contiguous Row Chunks) imbalance lower bound:
    the final row `T - 1` has `T` tiles, which is strictly more than `1.9x` the average row
    `(T + 1) / 2` for any `T >= 20`. -/
theorem last_row_exceeds_1_9x_average_row (T : Nat) (hT : 20 ≤ T) :
    10 * rowTiles (T - 1) > 19 * ((T + 1) / 2) := by
  unfold rowTiles
  omega

/-- Theorem 8: Strictly lower tiles (`j < i`) equal `skippedUpperTiles T` (exact diagonal symmetry). -/
theorem strictly_lower_equals_skipped_upper (T : Nat) (hT : 1 ≤ T) :
    activeCausalTiles T - T = skippedUpperTiles T := by
  have h1 := causal_plus_skipped_eq_dense T hT
  have h2 := gauss_active_causal_tiles T
  unfold denseTiles at h1
  have hmul : T * (T + 1) = T * T + T := by
    rw [Nat.mul_add, Nat.mul_one]
  omega

/-- Theorem 9: For any `T >= 2`, causal skipping executes strictly fewer tiles than dense attention. -/
theorem causal_skip_strictly_fewer_tiles (T : Nat) (hT : 2 ≤ T) :
    activeCausalTiles T < denseTiles T := by
  have h1 := causal_plus_skipped_eq_dense T (by omega)
  have hpos : 0 < skippedUpperTiles T := by
    unfold skippedUpperTiles
    have hge : 2 ≤ T * (T - 1) := by
      have : 2 * 1 ≤ T * (T - 1) := Nat.mul_le_mul hT (by omega)
      simpa using this
    omega
  omega

/-- Theorem 10: At `T = 2048` (128K context, B=64), causal skipping cuts active tiles from
    `4,194,304` to `2,098,176` (`> 49.97%` FLOP elimination). -/
theorem causal_skip_128k_saves_over_49_97_pct :
    activeCausalTiles 2048 = 2098176 ∧
    skippedUpperTiles 2048 * 10000 > 4997 * denseTiles 2048 := by
  decide

end CausalMaskSkipTriangleTile
