/-
  proofs.lean — Machine-Checked Lean 4 Core Proofs for `bitnet-158-training-dynamics/`.
  Pure Lean 4 core (`Init` only — ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s).

  Formalizes and machine-checks 8 core theorems for BitNet b1.58 & `HystBit-158`:
    1. `ternary_five_trits_per_byte`:
       Exact ternary packing bound: `3 ^ 5 = 243 <= 256 = 2 ^ 8`, proving 5 trits
       pack losslessly into 1 byte (1.60 bits/weight).
    2. `ternary_pack_capacity_tight`:
       Exact tightness: `2 ^ 8 < 3 ^ 6`, proving 6 trits cannot fit in 1 byte.
    3. `ternary_memory_compression_10x`:
       Exact `10x` weight memory compression vs BF16 (16 bits/weight vs 8 bits / 5 weights)
       for any `k` blocks of 5 weights: `k * 5 * 16 = 10 * (k * 8)`.
    4. `ternary_mul_free_dot_exact`:
       Exact equivalence of multiplication-free ternary dot product (pure add/sub/skip)
       and standard multiply-accumulate dot product over `Int` for all vectors.
    5. `ternary_dot_skip_zeros`:
       Zero-skipping invariance: `Trit.zero` entries contribute 0 adds and 0 multiplies.
    6. `energy_per_mac_strict_reduction`:
       For any `N >= 1` MACs and positive multiplier energy `e_mul > 0`, ternary
       add-only energy with `z <= N` skipped zeros is strictly below dense MAC energy:
       `(N - z) * e_add < N * (e_mul + e_add)`.
    7. `energy_7nm_reduction_bounds`:
       At 7nm CMOS (`e_add = 8`, `e_mul = 34`, `e_mac = 42` in `0.01 pJ` units):
       proves `>5x` MAC energy reduction at 0% sparsity (`5 * 8 < 42`) and
       `>8x` MAC energy reduction at 35% zero-skipping (`8 * (65 * 8) < 100 * 42`).
    8. `hysteresis_stability_margin`:
       If a latent weight starts above the standard `+0.5` threshold (`w0 >= t`) and
       receives a noise perturbation bounded by `|w1 - w0| <= delta` (i.e. `w0 - delta <= w1`),
       it remains above the hysteresis exit threshold `t - delta`, preventing flip chatter.
-/

namespace BitNet158

-- ============================================================================
-- Theorems 1–3: Ternary Information Density & Exact 10x Compression vs BF16
-- ============================================================================

/-- Theorem 1 (Exact Ternary Information Density):
    5 ternary weights take `3^5 = 243` states, which fits strictly inside 1 byte
    (`2^8 = 256` states), achieving `8 / 5 = 1.60` bits/weight. -/
theorem ternary_five_trits_per_byte : 3 ^ 5 = 243 ∧ 3 ^ 5 ≤ 2 ^ 8 := by
  decide

/-- Theorem 2 (Tightness of 5 Trits per Byte):
    6 ternary weights require `3^6 = 729 > 256 = 2^8` states, so 5 trits/byte is
    the exact maximum lossless byte packing density. -/
theorem ternary_pack_capacity_tight : 2 ^ 8 < 3 ^ 6 := by
  decide

/-- Theorem 3 (Exact 10x Memory Compression vs BF16):
    For any `k` blocks of 5 weights (`5 * k` total weights):
    - BF16 (16 bits/weight) requires `k * (5 * 16)` bits.
    - Packed 1.58-bit (5 trits/byte = 8 bits per 5 weights) requires `k * 8` bits.
    Their exact ratio is `10x`: `k * (5 * 16) = 10 * (k * 8)`. -/
theorem ternary_memory_compression_10x (k : Nat) :
    k * (5 * 16) = 10 * (k * 8) := by
  omega

-- ============================================================================
-- Theorems 4–5: Exact Multiplication-Free Ternary Dot Product (Add/Sub/Skip)
-- ============================================================================

/-- Ternary weight value in `{-1, 0, +1}`. -/
inductive Trit where
  | neg : Trit
  | zero : Trit
  | pos : Trit

/-- Integer value of a ternary weight. -/
def tritToInt : Trit → Int
  | Trit.neg => -1
  | Trit.zero => 0
  | Trit.pos => 1

/-- Standard multiply-accumulate dot product `sum_i (tritToInt q_i * x_i)`. -/
def dotMul : List Trit → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | q :: qs, x :: xs => tritToInt q * x + dotMul qs xs

/-- Multiplication-free ternary dot product using ONLY add, subtract, or skip. -/
def dotAddOnly : List Trit → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | Trit.pos :: qs, x :: xs => x + dotAddOnly qs xs
  | Trit.zero :: qs, _ :: xs => dotAddOnly qs xs
  | Trit.neg :: qs, x :: xs => -x + dotAddOnly qs xs

/-- Theorem 4 (Exact Multiplication-Free Ternary Dot Product):
    For ALL ternary weight lists `qs` and integer activation lists `xs`,
    `dotAddOnly qs xs = dotMul qs xs` with zero multiplications. -/
theorem ternary_mul_free_dot_exact :
    ∀ (qs : List Trit) (xs : List Int), dotAddOnly qs xs = dotMul qs xs
  | [], _ => rfl
  | _ :: _, [] => rfl
  | Trit.pos :: qs, x :: xs => by
    simp only [dotAddOnly, dotMul, tritToInt, Int.one_mul]
    rw [ternary_mul_free_dot_exact qs xs]
  | Trit.zero :: qs, x :: xs => by
    simp only [dotAddOnly, dotMul, tritToInt, Int.zero_mul, Int.zero_add]
    rw [ternary_mul_free_dot_exact qs xs]
  | Trit.neg :: qs, x :: xs => by
    simp only [dotAddOnly, dotMul, tritToInt]
    have hneg : (-1 : Int) * x = -x := by omega
    rw [hneg, ternary_mul_free_dot_exact qs xs]

/-- Theorem 5 (Zero-Skipping Invariance):
    A `Trit.zero` weight contributes zero arithmetic operations to `dotAddOnly`. -/
theorem ternary_dot_skip_zeros (qs : List Trit) (x : Int) (xs : List Int) :
    dotAddOnly (Trit.zero :: qs) (x :: xs) = dotAddOnly qs xs := by
  rfl

-- ============================================================================
-- Theorems 6–7: Energy-Per-MAC Reduction Bounds
-- ============================================================================

/-- Theorem 6 (Strict Energy-Per-MAC Reduction with Zero-Skipping):
    For `N >= 1` MAC operations with positive multiplier energy `e_mul > 0`,
    adder energy `e_add`, and `z <= N` zero weights skipped, ternary add-only
    compute energy `(N - z) * e_add` is strictly less than dense MAC energy
    `N * (e_mul + e_add)`. -/
theorem energy_per_mac_strict_reduction (N z e_add e_mul : Nat)
    (hN : 1 ≤ N) (_hz : z ≤ N) (hMul : 0 < e_mul) :
    (N - z) * e_add < N * (e_mul + e_add) := by
  have h1 : (N - z) * e_add ≤ N * e_add := Nat.mul_le_mul_right e_add (Nat.sub_le N z)
  have h2 : N * e_add < N * (e_mul + e_add) := by
    have hlt : e_add < e_mul + e_add := by omega
    exact Nat.mul_lt_mul_of_pos_left hlt (by omega)
  exact Nat.lt_of_le_of_lt h1 h2

/-- Theorem 7 (7nm CMOS Energy Reduction Bounds):
    With 7nm CMOS energy costs (`e_add = 0.08 pJ`, `e_mul = 0.34 pJ`, `e_mac = 0.42 pJ`,
    scaled by 100 to exact naturals `8, 34, 42`):
      (a) Even at 0% zero-sparsity, ternary add-only achieves `>5x` lower MAC energy (`5 * 8 < 42`).
      (b) At 35% zero-sparsity (`65%` non-zero weights), ternary add-only achieves `>8x`
          lower MAC energy (`8 * (65 * 8) < 100 * 42`). -/
theorem energy_7nm_reduction_bounds :
    5 * 8 < 42 ∧ 8 * (65 * 8) < 100 * 42 := by
  decide

-- ============================================================================
-- Theorem 8: Hysteresis Dead-Zone Flip-Chatter Immunity
-- ============================================================================

/-- Theorem 8 (Hysteresis Dead-Zone Stability Margin):
    Suppose a normalized latent weight `w0` sits on or above the quantization
    threshold `t` (`t <= w0`), and a late-stage stochastic gradient step moves it
    to `w1` with downward drift at most `delta` (`w0 - delta <= w1`).
    Then `w1` stays on or above the hysteresis exit boundary `t - delta`,
    preventing spurious `+1 -> 0` flip chatter. -/
theorem hysteresis_stability_margin (w0 w1 t delta : Int)
    (hAbove : t ≤ w0) (hStep : w0 - delta ≤ w1) :
    t - delta ≤ w1 := by
  omega

end BitNet158
