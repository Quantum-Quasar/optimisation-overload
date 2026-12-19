/-
  Algorithm-Based Fault Tolerance (ABFT) Checksums for Silent Data Corruption (SDC) Detection
  Formal Verification in Pure Lean 4 Core (`Init` only — zero Mathlib, zero sorry, zero custom axioms).

  Formalizes:
    1. Exact algebraic ABFT associativity / bilinearity identities (general list dot product + 2-row GEMM)
    2. Single-entry corruption detectability under any non-zero weight vector
    3. Unweighted all-ones opposite-sign cancellation blind spot vs distinct-weight detection
    4. FLOP overhead ratio `(M + N) / (M * N) < 1%` vs DMR `100%` overhead
    5. Multi-vector false-negative probability denominator exponential growth (`d^r`)
-/

namespace ABFTGuard

/-- Exact integer dot product of two lists. -/
def dotInt : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotInt xs ys

/-- Theorem 1: Exact Algebraic ABFT Vector Bilinearity.
    Scaling the left vector by weight `w` commutes exactly with the dot product:
    `w * dotInt xs ys = dotInt (xs.map (w * ·)) ys`. -/
theorem abft_vector_bilinearity (w : Int) (xs ys : List Int) :
    w * dotInt xs ys = dotInt (xs.map (fun x => w * x)) ys := by
  induction xs generalizing ys with
  | nil =>
    simp [dotInt]
  | cons x xs ih =>
    cases ys with
    | nil =>
      simp [dotInt]
    | cons y ys =>
      simp only [List.map_cons, dotInt]
      rw [Int.mul_add, ← Int.mul_assoc, ih ys]

/-- Theorem 2: Exact ABFT Matrix-Multiplication Associativity Identity `w^T (A B) = (w^T A) B`.
    For any 2-row left weight vector `(w1, w2)`, matrix rows `(a1, a2)` and `(c1, c2)`,
    and right column `(b1, b2)`, left-checksummed output equals checksummed-left product. -/
theorem abft_gemm_associativity_2x2 (w1 w2 a1 a2 c1 c2 b1 b2 : Int) :
    w1 * (a1 * b1 + a2 * b2) + w2 * (c1 * b1 + c2 * b2) =
    (w1 * a1 + w2 * c1) * b1 + (w1 * a2 + w2 * c2) * b2 := by
  rw [Int.mul_add, Int.mul_add, Int.add_mul, Int.add_mul]
  rw [Int.mul_assoc, Int.mul_assoc, Int.mul_assoc, Int.mul_assoc]
  omega

/-- Theorem 3: Single-Entry Corruption Detectability Under Non-Zero Weight.
    If output entry `c` is corrupted by `delta ≠ 0` and weight `w ≠ 0`, then
    the checksum residual `w * (c + delta) - w * c = w * delta` is strictly non-zero. -/
theorem single_entry_corruption_detectable (w c delta : Int)
    (hw : w ≠ 0) (hd : delta ≠ 0) :
    w * (c + delta) - w * c ≠ 0 := by
  have hres : w * (c + delta) - w * c = w * delta := by
    rw [Int.mul_add]
    omega
  rw [hres]
  intro hzero
  have hdisj := Int.mul_eq_zero.mp hzero
  cases hdisj with
  | inl h1 => exact hw h1
  | inr h2 => exact hd h2

/-- Theorem 4: Unweighted All-Ones Opposite-Sign Cancellation Blind Spot.
    With unweighted checksum `e = [1, 1]`, paired opposite-sign corruptions `+delta` and `-delta`
    yield identically zero checksum residual (100% undetectable). -/
theorem unweighted_cancellation_blind_spot (c1 c2 delta : Int) :
    (1 * (c1 + delta) + 1 * (c2 - delta)) - (1 * c1 + 1 * c2) = 0 := by
  omega

/-- Theorem 5: Distinct-Weight Detection Breaks Opposite-Sign Cancellation.
    If `w1 ≠ w2` (as in prime/Rademacher randomized weights) and `delta ≠ 0`,
    paired opposite-sign corruption `(delta, -delta)` produces a non-zero residual. -/
theorem distinct_weight_breaks_cancellation (w1 w2 c1 c2 delta : Int)
    (hne : w1 ≠ w2) (hd : delta ≠ 0) :
    (w1 * (c1 + delta) + w2 * (c2 - delta)) - (w1 * c1 + w2 * c2) ≠ 0 := by
  have hres : (w1 * (c1 + delta) + w2 * (c2 - delta)) - (w1 * c1 + w2 * c2) = (w1 - w2) * delta := by
    rw [Int.mul_add, Int.mul_sub, Int.sub_mul]
    omega
  rw [hres]
  intro hzero
  have hdisj := Int.mul_eq_zero.mp hzero
  cases hdisj with
  | inl h1 => exact hne (Int.sub_eq_zero.mp h1)
  | inr h2 => exact hd h2

/-- Theorem 6: Sub-1% ABFT FLOP Overhead Ratio for Large Tensor Core GEMMs.
    For GEMM dimensions `M ≥ 256` and `N ≥ 256`, the checksum FLOP overhead fraction
    `(M + N) / (M * N)` is strictly less than `1%` (`100 * (M + N) < M * N`). -/
theorem abft_sub_one_percent_overhead (M N : Nat) (hM : 256 ≤ M) (hN : 256 ≤ N) :
    100 * (M + N) < M * N := by
  have h1 : 128 * M + 128 * N ≤ M * N := by
    have hMN1 : 128 * M + 128 * M ≤ M * N := by
      have : 256 * M ≤ N * M := Nat.mul_le_mul_right M hN
      rw [Nat.mul_comm N M] at this
      omega
    have hMN2 : 128 * N + 128 * N ≤ M * N := by
      have : 256 * N ≤ M * N := Nat.mul_le_mul_right N hM
      omega
    omega
  omega

/-- Theorem 7: Strict FLOP Dominance of Multi-Vector ABFT Over DMR (100% Overhead).
    With `r` checksum vectors satisfying `r * (M + N) < M * N`, total ABFT FLOPs
    `2 * M * N * K + 2 * r * (M + N) * K` are strictly less than DMR's `4 * M * N * K`. -/
theorem abft_strictly_beats_dmr_flops (M N K r : Nat)
    (hK : 0 < K)
    (h_small : r * (M + N) < M * N) :
    2 * M * N * K + 2 * r * (M + N) * K < 4 * M * N * K := by
  have hmul : r * (M + N) * K < M * N * K := Nat.mul_lt_mul_of_pos_right h_small hK
  have h2 : 2 * (r * (M + N) * K) < 2 * (M * N * K) := by omega
  have hL : 2 * r * (M + N) * K = 2 * (r * (M + N) * K) := by
    rw [Nat.mul_assoc, Nat.mul_assoc, Nat.mul_assoc]
  have hR1 : 2 * M * N * K = 2 * (M * N * K) := by
    rw [Nat.mul_assoc, Nat.mul_assoc, Nat.mul_assoc]
  have hR2 : 4 * M * N * K = 4 * (M * N * K) := by
    rw [Nat.mul_assoc, Nat.mul_assoc, Nat.mul_assoc]
  omega

/-- Theorem 8: Multi-Vector False-Negative Probability Exponential Decay.
    With `r` independent randomized checksum vectors each having miss rate `≤ 1 / d` (`d ≥ 2`),
    the inverse miss bound `d^r` strictly increases with every additional vector and satisfies `2^r ≤ d^r`. -/
theorem multi_vector_fn_decay (d r : Nat) (hd : 2 ≤ d) :
    d ^ r < d ^ (r + 1) ∧ 2 ^ r ≤ d ^ r := by
  constructor
  · have hpos : 0 < d ^ r := Nat.pow_pos (by omega)
    rw [Nat.pow_succ]
    have h2 : d ^ r * 2 ≤ d ^ r * d := Nat.mul_le_mul_left (d ^ r) hd
    omega
  · exact Nat.pow_le_pow_left hd r

end ABFTGuard
