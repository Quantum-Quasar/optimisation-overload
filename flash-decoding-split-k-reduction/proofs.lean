/-!
# Formal Proofs: FlashDecoding Split-K Wave Quantization & Tree LSE Reduction
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace FlashDecodingSplitK

/-- Total Stage-1 CTAs launched: `B * H_kv * P`. -/
def totalCTAs (B H_kv P : Nat) : Nat := B * H_kv * P

/-- Number of SM waves (ceiling division `(W + S - 1) / S`). -/
def numWaves (W S : Nat) : Nat := (W + S - 1) / S

/-- Stage-2 scratchpad elements for `P` splits: `B * H_q * P * d`. -/
def scratchpadElems (B H_q P d : Nat) : Nat := B * H_q * P * d

/-- Theorem 1: Exact wave-quantized alignment — when `totalCTAs = k * S`,
    `numWaves (k * S) S = k` with zero tail-wave bubble (`S >= 1, k >= 1`). -/
theorem exact_wave_quantization (k S : Nat) (hk : 1 ≤ k) (hS : 1 ≤ S) :
    numWaves (k * S) S = k := by
  unfold numWaves
  have h1 : k * S + S - 1 = (k - 1) * S + (S - 1) + S := by
    have : k * S = (k - 1) * S + S := by
      calc k * S = ((k - 1) + 1) * S := by congr 1; omega
        _ = (k - 1) * S + 1 * S := Nat.add_mul (k - 1) 1 S
        _ = (k - 1) * S + S := by simp
    omega
  have h2 : k * S + S - 1 = (S - 1) + k * S := by omega
  rw [h2, Nat.add_mul_div_right (S - 1) k (by omega)]
  have hlt : S - 1 < S := by omega
  rw [Nat.div_eq_of_lt hlt]
  omega

/-- Theorem 2: Exact KV token conservation across `P` Split-K partitions. -/
theorem splitk_token_conservation (L P : Nat) :
    P * (L / P) + L % P = L := by
  exact Nat.div_add_mod L P

/-- Theorem 3: Concrete H100 (`S = 132`) no-SplitK (`B = 1, H_kv = 8, P = 1`) uses `< 7%` of SMs. -/
theorem h100_no_splitk_under_7pct_util :
    100 * totalCTAs 1 8 1 < 7 * 132 := by
  unfold totalCTAs
  omega

/-- Theorem 4: Stage-2 scratchpad memory grows strictly monotonically with `P`. -/
theorem scratchpad_strictly_increasing_in_P (B H_q P1 P2 d : Nat)
    (hB : 1 ≤ B) (hH : 1 ≤ H_q) (hd : 1 ≤ d) (h12 : P1 < P2) :
    scratchpadElems B H_q P1 d < scratchpadElems B H_q P2 d := by
  unfold scratchpadElems
  have hBH : 0 < B * H_q := Nat.mul_pos (by omega) (by omega)
  have h1 : B * H_q * P1 < B * H_q * P2 := Nat.mul_lt_mul_of_pos_left h12 hBH
  exact Nat.mul_lt_mul_of_pos_right h1 (by omega)

/-- Theorem 5: Over-splitting (`P = 2048` vs `P = 16`) inflates Stage-2 scratchpad by exact `128x`. -/
theorem oversplit_scratchpad_128x (B H_q d : Nat) :
    128 * scratchpadElems B H_q 16 d = scratchpadElems B H_q 2048 d := by
  unfold scratchpadElems
  have h1 : 128 * (B * H_q * 16 * d) = (128 * 16) * (B * H_q * d) := by
    calc 128 * (B * H_q * 16 * d)
        = 128 * ((B * H_q) * (16 * d)) := by rw [Nat.mul_assoc (B * H_q) 16 d]
      _ = 128 * ((16 * d) * (B * H_q)) := by rw [Nat.mul_comm (B * H_q) (16 * d)]
      _ = 128 * (16 * (d * (B * H_q))) := by rw [Nat.mul_assoc 16 d (B * H_q)]
      _ = (128 * 16) * (d * (B * H_q)) := (Nat.mul_assoc 128 16 _).symm
      _ = (128 * 16) * ((B * H_q) * d) := by rw [Nat.mul_comm d (B * H_q)]
  have h2 : B * H_q * 2048 * d = 2048 * (B * H_q * d) := by
    calc B * H_q * 2048 * d
        = (B * H_q) * (2048 * d) := Nat.mul_assoc (B * H_q) 2048 d
      _ = (2048 * d) * (B * H_q) := Nat.mul_comm (B * H_q) (2048 * d)
      _ = 2048 * (d * (B * H_q)) := Nat.mul_assoc 2048 d (B * H_q)
      _ = 2048 * ((B * H_q) * d) := by rw [Nat.mul_comm d (B * H_q)]
  rw [h1, h2]

/-- Theorem 6: Tree reduction depth beats linear scan — `2^k >= k + 1` for all `k`. -/
theorem tree_depth_exp_growth (k : Nat) :
    k + 1 ≤ 2 ^ k := by
  induction k with
  | zero => simp
  | succ n ih =>
    have hpow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by
      rw [Nat.pow_succ]
      omega
    omega

/-- Theorem 7: Strict exponential separation for `k >= 2`: `k < 2^k` (e.g. `4` tree steps for `16` splits). -/
theorem tree_depth_strictly_less_linear (k : Nat) :
    k < 2 ^ k := by
  have h := tree_depth_exp_growth k
  omega

/-- Theorem 8: Adding a single split past an exact wave boundary (`k * S + 1`) incurs a full extra wave. -/
theorem tail_wave_penalty_on_overflow (k S : Nat) (hS : 2 ≤ S) :
    numWaves (k * S + 1) S = k + 1 := by
  unfold numWaves
  have h1 : k * S + 1 + S - 1 = k * S + S := by omega
  have h2 : k * S + S = (k + 1) * S := by
    rw [Nat.add_mul, Nat.one_mul]
  rw [h1, h2, Nat.mul_div_cancel (k + 1) (by omega)]

/-- Theorem 9: Splitting `P` partitions guarantees `L / P` per split is non-increasing in `P`. -/
theorem split_len_monotone_decreasing (L P1 P2 : Nat) (h1 : 1 ≤ P1) (h12 : P1 ≤ P2) :
    L / P2 ≤ L / P1 := by
  exact Nat.div_le_div_left h12 (by omega)

/-- Theorem 10: Wave-quantized Split-K (`P = 16` on `B=1, H_kv=8, S=132`) launches `128` CTAs in `1` wave (`>96%` SM util). -/
theorem h100_wave_quantized_16_single_wave :
    totalCTAs 1 8 16 = 128 ∧ numWaves 128 132 = 1 ∧ 100 * 128 > 96 * 132 := by
  unfold totalCTAs numWaves
  omega

end FlashDecodingSplitK
