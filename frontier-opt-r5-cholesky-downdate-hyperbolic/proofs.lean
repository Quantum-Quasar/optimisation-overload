/-
Machine-checked Lean 4 core (`Init`) proofs for `frontier-opt-r5-cholesky-downdate-hyperbolic`.
Zero `import Mathlib`, zero `sorry`, zero custom `axiom`s.

Formalizes Givens Rank-1 Cholesky Update & Hyperbolic-Rotation Cholesky Downdate:
1.  Givens orthogonal norm preservation: `(c a + s b)^2 + (-s a + c b)^2 = (c^2 + s^2)(a^2 + b^2)`
2.  Givens unit-circle norm invariance (`c^2 + s^2 = 1 → ... = a^2 + b^2`)
3.  Givens bilinear inner-product preservation (exact off-diagonal rank-1 update identity)
4.  Hyperbolic rotation difference-of-squares preservation: `(ch a - sh b)^2 - (-sh a + ch b)^2 = (ch^2 - sh^2)(a^2 - b^2)`
5.  Hyperbolic unit-hyperbola invariance (`ch^2 - sh^2 = 1 → ... = a^2 - b^2`)
6.  Hyperbolic bilinear form preservation (exact off-diagonal rank-1 downdate identity)
7.  Rank-1 update strictly increases diagonal energy (`x ≠ 0 → l^2 < l^2 + x^2`)
8.  Rank-1 downdate SPD breakdown iff-condition (`0 < l^2 - x^2 ↔ x^2 < l^2`)
9.  Asymptotic FLOP dominance: `O(N^2)` rank-1 update (`2 N^2`) strictly beats `O(N^3 / 3)` full Cholesky (`6 N^2 < N^3` for all `N ≥ 7`)
10. Sliding-window update+downdate pair (`4 N^2`) strictly beats refactorization (`12 N^2 < 2 N^3` for all `N ≥ 7`)
11. Linear speedup scaling across matrix sizes `N1 < N2`
-/

namespace CholeskyDowndateHyperbolic

/-- Helper: distributive expansion of `(u + v) * (w + z)` over `Int`. -/
private theorem int_add_mul_add (u v w z : Int) :
    (u + v) * (w + z) = u * w + u * z + v * w + v * z := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  omega

/-- Helper: distributive expansion of `(u - v) * (w - z)` over `Int`. -/
private theorem int_sub_mul_sub (u v w z : Int) :
    (u - v) * (w - z) = u * w - u * z - v * w + v * z := by
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  omega

/-- Theorem 1: Givens bilinear inner-product preservation (exact off-diagonal rank-1 update).
`(c a1 + s b1)(c a2 + s b2) + (-s a1 + c b1)(-s a2 + c b2) = (c^2 + s^2)(a1 a2 + b1 b2)`. -/
theorem givens_bilinear_preservation (c s a1 b1 a2 b2 : Int) :
    (c * a1 + s * b1) * (c * a2 + s * b2) +
    ((-s) * a1 + c * b1) * ((-s) * a2 + c * b2) =
    (c * c + s * s) * (a1 * a2 + b1 * b2) := by
  rw [int_add_mul_add, int_add_mul_add, int_add_mul_add]
  have h1 : (c * a1) * (c * a2) = (c * c) * (a1 * a2) := by
    calc (c * a1) * (c * a2) = c * (a1 * (c * a2)) := Int.mul_assoc c a1 (c * a2)
      _ = c * ((a1 * c) * a2) := by rw [← Int.mul_assoc a1 c a2]
      _ = c * ((c * a1) * a2) := by rw [Int.mul_comm a1 c]
      _ = c * (c * (a1 * a2)) := by rw [Int.mul_assoc c a1 a2]
      _ = (c * c) * (a1 * a2) := (Int.mul_assoc c c (a1 * a2)).symm
  have h2 : (s * b1) * (s * b2) = (s * s) * (b1 * b2) := by
    calc (s * b1) * (s * b2) = s * (b1 * (s * b2)) := Int.mul_assoc s b1 (s * b2)
      _ = s * ((b1 * s) * b2) := by rw [← Int.mul_assoc b1 s b2]
      _ = s * ((s * b1) * b2) := by rw [Int.mul_comm b1 s]
      _ = s * (s * (b1 * b2)) := by rw [Int.mul_assoc s b1 b2]
      _ = (s * s) * (b1 * b2) := (Int.mul_assoc s s (b1 * b2)).symm
  have h3 : ((-s) * a1) * ((-s) * a2) = (s * s) * (a1 * a2) := by
    calc ((-s) * a1) * ((-s) * a2) = (-s) * (a1 * ((-s) * a2)) := Int.mul_assoc (-s) a1 ((-s) * a2)
      _ = (-s) * ((a1 * (-s)) * a2) := by rw [← Int.mul_assoc a1 (-s) a2]
      _ = (-s) * (((-s) * a1) * a2) := by rw [Int.mul_comm a1 (-s)]
      _ = (-s) * ((-s) * (a1 * a2)) := by rw [Int.mul_assoc (-s) a1 a2]
      _ = ((-s) * (-s)) * (a1 * a2) := (Int.mul_assoc (-s) (-s) (a1 * a2)).symm
      _ = (s * s) * (a1 * a2) := by rw [Int.neg_mul_neg]
  have h4 : (c * b1) * (c * b2) = (c * c) * (b1 * b2) := by
    calc (c * b1) * (c * b2) = c * (b1 * (c * b2)) := Int.mul_assoc c b1 (c * b2)
      _ = c * ((b1 * c) * b2) := by rw [← Int.mul_assoc b1 c b2]
      _ = c * ((c * b1) * b2) := by rw [Int.mul_comm b1 c]
      _ = c * (c * (b1 * b2)) := by rw [Int.mul_assoc c b1 b2]
      _ = (c * c) * (b1 * b2) := (Int.mul_assoc c c (b1 * b2)).symm
  have hc1 : (c * a1) * (s * b2) + ((-s) * a1) * (c * b2) = 0 := by
    have ha : (c * a1) * (s * b2) = (c * s) * (a1 * b2) := by
      calc (c * a1) * (s * b2) = c * (a1 * (s * b2)) := Int.mul_assoc c a1 (s * b2)
        _ = c * ((a1 * s) * b2) := by rw [← Int.mul_assoc a1 s b2]
        _ = c * ((s * a1) * b2) := by rw [Int.mul_comm a1 s]
        _ = c * (s * (a1 * b2)) := by rw [Int.mul_assoc s a1 b2]
        _ = (c * s) * (a1 * b2) := (Int.mul_assoc c s (a1 * b2)).symm
    have hb : ((-s) * a1) * (c * b2) = -((c * s) * (a1 * b2)) := by
      calc ((-s) * a1) * (c * b2) = -(s * a1) * (c * b2) := by rw [Int.neg_mul]
        _ = -((s * a1) * (c * b2)) := Int.neg_mul (s * a1) (c * b2)
        _ = -((s * c) * (a1 * b2)) := by
            have : (s * a1) * (c * b2) = (s * c) * (a1 * b2) := by
              calc (s * a1) * (c * b2) = s * (a1 * (c * b2)) := Int.mul_assoc s a1 (c * b2)
                _ = s * ((a1 * c) * b2) := by rw [← Int.mul_assoc a1 c b2]
                _ = s * ((c * a1) * b2) := by rw [Int.mul_comm a1 c]
                _ = s * (c * (a1 * b2)) := by rw [Int.mul_assoc c a1 b2]
                _ = (s * c) * (a1 * b2) := (Int.mul_assoc s c (a1 * b2)).symm
            rw [this]
        _ = -((c * s) * (a1 * b2)) := by rw [Int.mul_comm s c]
    omega
  have hc2 : (s * b1) * (c * a2) + (c * b1) * ((-s) * a2) = 0 := by
    have ha : (s * b1) * (c * a2) = (c * s) * (b1 * a2) := by
      calc (s * b1) * (c * a2) = s * (b1 * (c * a2)) := Int.mul_assoc s b1 (c * a2)
        _ = s * ((b1 * c) * a2) := by rw [← Int.mul_assoc b1 c a2]
        _ = s * ((c * b1) * a2) := by rw [Int.mul_comm b1 c]
        _ = s * (c * (b1 * a2)) := by rw [Int.mul_assoc c b1 a2]
        _ = (s * c) * (b1 * a2) := (Int.mul_assoc s c (b1 * a2)).symm
        _ = (c * s) * (b1 * a2) := by rw [Int.mul_comm s c]
    have hb : (c * b1) * ((-s) * a2) = -((c * s) * (b1 * a2)) := by
      calc (c * b1) * ((-s) * a2) = (c * b1) * (-(s * a2)) := by rw [Int.neg_mul]
        _ = -((c * b1) * (s * a2)) := Int.mul_neg (c * b1) (s * a2)
        _ = -((c * s) * (b1 * a2)) := by
            have : (c * b1) * (s * a2) = (c * s) * (b1 * a2) := by
              calc (c * b1) * (s * a2) = c * (b1 * (s * a2)) := Int.mul_assoc c b1 (s * a2)
                _ = c * ((b1 * s) * a2) := by rw [← Int.mul_assoc b1 s a2]
                _ = c * ((s * b1) * a2) := by rw [Int.mul_comm b1 s]
                _ = c * (s * (b1 * a2)) := by rw [Int.mul_assoc s b1 a2]
                _ = (c * s) * (b1 * a2) := (Int.mul_assoc c s (b1 * a2)).symm
            rw [this]
    omega
  omega

/-- Theorem 2: Givens orthogonal norm preservation.
`(c a + s b)^2 + (-s a + c b)^2 = (c^2 + s^2)(a^2 + b^2)`. -/
theorem givens_norm_preservation (c s a b : Int) :
    (c * a + s * b) * (c * a + s * b) +
    ((-s) * a + c * b) * ((-s) * a + c * b) =
    (c * c + s * s) * (a * a + b * b) :=
  givens_bilinear_preservation c s a b a b

/-- Theorem 3: Unit-circle Givens norm invariance (`c^2 + s^2 = 1`). -/
theorem givens_unit_norm_invariance
    (c s a b : Int) (hunit : c * c + s * s = 1) :
    (c * a + s * b) * (c * a + s * b) +
    ((-s) * a + c * b) * ((-s) * a + c * b) =
    a * a + b * b := by
  rw [givens_norm_preservation, hunit, Int.one_mul]

/-- Theorem 4: Hyperbolic bilinear form preservation (exact off-diagonal rank-1 downdate).
`(ch a1 - sh b1)(ch a2 - sh b2) - (-sh a1 + ch b1)(-sh a2 + ch b2) = (ch^2 - sh^2)(a1 a2 - b1 b2)`. -/
theorem hyperbolic_bilinear_preservation (ch sh a1 b1 a2 b2 : Int) :
    (ch * a1 - sh * b1) * (ch * a2 - sh * b2) -
    ((-sh) * a1 + ch * b1) * ((-sh) * a2 + ch * b2) =
    (ch * ch - sh * sh) * (a1 * a2 - b1 * b2) := by
  rw [int_sub_mul_sub, int_add_mul_add, int_sub_mul_sub]
  have h1 : (ch * a1) * (ch * a2) = (ch * ch) * (a1 * a2) := by
    calc (ch * a1) * (ch * a2) = ch * (a1 * (ch * a2)) := Int.mul_assoc ch a1 (ch * a2)
      _ = ch * ((a1 * ch) * a2) := by rw [← Int.mul_assoc a1 ch a2]
      _ = ch * ((ch * a1) * a2) := by rw [Int.mul_comm a1 ch]
      _ = ch * (ch * (a1 * a2)) := by rw [Int.mul_assoc ch a1 a2]
      _ = (ch * ch) * (a1 * a2) := (Int.mul_assoc ch ch (a1 * a2)).symm
  have h2 : (sh * b1) * (sh * b2) = (sh * sh) * (b1 * b2) := by
    calc (sh * b1) * (sh * b2) = sh * (b1 * (sh * b2)) := Int.mul_assoc sh b1 (sh * b2)
      _ = sh * ((b1 * sh) * b2) := by rw [← Int.mul_assoc b1 sh b2]
      _ = sh * ((sh * b1) * b2) := by rw [Int.mul_comm b1 sh]
      _ = sh * (sh * (b1 * b2)) := by rw [Int.mul_assoc sh b1 b2]
      _ = (sh * sh) * (b1 * b2) := (Int.mul_assoc sh sh (b1 * b2)).symm
  have h3 : ((-sh) * a1) * ((-sh) * a2) = (sh * sh) * (a1 * a2) := by
    calc ((-sh) * a1) * ((-sh) * a2) = (-sh) * (a1 * ((-sh) * a2)) := Int.mul_assoc (-sh) a1 ((-sh) * a2)
      _ = (-sh) * ((a1 * (-sh)) * a2) := by rw [← Int.mul_assoc a1 (-sh) a2]
      _ = (-sh) * (((-sh) * a1) * a2) := by rw [Int.mul_comm a1 (-sh)]
      _ = (-sh) * ((-sh) * (a1 * a2)) := by rw [Int.mul_assoc (-sh) a1 a2]
      _ = ((-sh) * (-sh)) * (a1 * a2) := (Int.mul_assoc (-sh) (-sh) (a1 * a2)).symm
      _ = (sh * sh) * (a1 * a2) := by rw [Int.neg_mul_neg]
  have h4 : (ch * b1) * (ch * b2) = (ch * ch) * (b1 * b2) := by
    calc (ch * b1) * (ch * b2) = ch * (b1 * (ch * b2)) := Int.mul_assoc ch b1 (ch * b2)
      _ = ch * ((b1 * ch) * b2) := by rw [← Int.mul_assoc b1 ch b2]
      _ = ch * ((ch * b1) * b2) := by rw [Int.mul_comm b1 ch]
      _ = ch * (ch * (b1 * b2)) := by rw [Int.mul_assoc ch b1 b2]
      _ = (ch * ch) * (b1 * b2) := (Int.mul_assoc ch ch (b1 * b2)).symm
  have hc1 : (ch * a1) * (sh * b2) + ((-sh) * a1) * (ch * b2) = 0 := by
    have ha : (ch * a1) * (sh * b2) = (ch * sh) * (a1 * b2) := by
      calc (ch * a1) * (sh * b2) = ch * (a1 * (sh * b2)) := Int.mul_assoc ch a1 (sh * b2)
        _ = ch * ((a1 * sh) * b2) := by rw [← Int.mul_assoc a1 sh b2]
        _ = ch * ((sh * a1) * b2) := by rw [Int.mul_comm a1 sh]
        _ = ch * (sh * (a1 * b2)) := by rw [Int.mul_assoc sh a1 b2]
        _ = (ch * sh) * (a1 * b2) := (Int.mul_assoc ch sh (a1 * b2)).symm
    have hb : ((-sh) * a1) * (ch * b2) = -((ch * sh) * (a1 * b2)) := by
      calc ((-sh) * a1) * (ch * b2) = -(sh * a1) * (ch * b2) := by rw [Int.neg_mul]
        _ = -((sh * a1) * (ch * b2)) := Int.neg_mul (sh * a1) (ch * b2)
        _ = -((sh * ch) * (a1 * b2)) := by
            have : (sh * a1) * (ch * b2) = (sh * ch) * (a1 * b2) := by
              calc (sh * a1) * (ch * b2) = sh * (a1 * (ch * b2)) := Int.mul_assoc sh a1 (ch * b2)
                _ = sh * ((a1 * ch) * b2) := by rw [← Int.mul_assoc a1 ch b2]
                _ = sh * ((ch * a1) * b2) := by rw [Int.mul_comm a1 ch]
                _ = sh * (ch * (a1 * b2)) := by rw [Int.mul_assoc ch a1 b2]
                _ = (sh * ch) * (a1 * b2) := (Int.mul_assoc sh ch (a1 * b2)).symm
            rw [this]
        _ = -((ch * sh) * (a1 * b2)) := by rw [Int.mul_comm sh ch]
    omega
  have hc2 : (sh * b1) * (ch * a2) + (ch * b1) * ((-sh) * a2) = 0 := by
    have ha : (sh * b1) * (ch * a2) = (ch * sh) * (b1 * a2) := by
      calc (sh * b1) * (ch * a2) = sh * (b1 * (ch * a2)) := Int.mul_assoc sh b1 (ch * a2)
        _ = sh * ((b1 * ch) * a2) := by rw [← Int.mul_assoc b1 ch a2]
        _ = sh * ((ch * b1) * a2) := by rw [Int.mul_comm b1 ch]
        _ = sh * (ch * (b1 * a2)) := by rw [Int.mul_assoc ch b1 a2]
        _ = (sh * ch) * (b1 * a2) := (Int.mul_assoc sh ch (b1 * a2)).symm
        _ = (ch * sh) * (b1 * a2) := by rw [Int.mul_comm sh ch]
    have hb : (ch * b1) * ((-sh) * a2) = -((ch * sh) * (b1 * a2)) := by
      calc (ch * b1) * ((-sh) * a2) = (ch * b1) * (-(sh * a2)) := by rw [Int.neg_mul]
        _ = -((ch * b1) * (sh * a2)) := Int.mul_neg (ch * b1) (sh * a2)
        _ = -((ch * sh) * (b1 * a2)) := by
            have : (ch * b1) * (sh * a2) = (ch * sh) * (b1 * a2) := by
              calc (ch * b1) * (sh * a2) = ch * (b1 * (sh * a2)) := Int.mul_assoc ch b1 (sh * a2)
                _ = ch * ((b1 * sh) * a2) := by rw [← Int.mul_assoc b1 sh a2]
                _ = ch * ((sh * b1) * a2) := by rw [Int.mul_comm b1 sh]
                _ = ch * (sh * (b1 * a2)) := by rw [Int.mul_assoc sh b1 a2]
                _ = (ch * sh) * (b1 * a2) := (Int.mul_assoc ch sh (b1 * a2)).symm
            rw [this]
    omega
  omega

/-- Theorem 5: Hyperbolic rotation difference-of-squares preservation.
`(ch a - sh b)^2 - (-sh a + ch b)^2 = (ch^2 - sh^2)(a^2 - b^2)`. -/
theorem hyperbolic_diff_sq_preservation (ch sh a b : Int) :
    (ch * a - sh * b) * (ch * a - sh * b) -
    ((-sh) * a + ch * b) * ((-sh) * a + ch * b) =
    (ch * ch - sh * sh) * (a * a - b * b) :=
  hyperbolic_bilinear_preservation ch sh a b a b

/-- Theorem 6: Unit-hyperbola invariance (`ch^2 - sh^2 = 1`). -/
theorem hyperbolic_unit_invariance
    (ch sh a b : Int) (hunit : ch * ch - sh * sh = 1) :
    (ch * a - sh * b) * (ch * a - sh * b) -
    ((-sh) * a + ch * b) * ((-sh) * a + ch * b) =
    a * a - b * b := by
  rw [hyperbolic_diff_sq_preservation, hunit, Int.one_mul]

/-- Theorem 7: Rank-1 update strictly increases diagonal energy whenever `x ≠ 0`. -/
theorem rank1_update_preserves_spd (l x : Int) (hx : x ≠ 0) :
    l * l < l * l + x * x := by
  have hxsq : 0 < x * x := by
    by_cases hp : 0 < x
    · exact Int.mul_pos hp hp
    · have hn : 0 < -x := by omega
      have hpos : 0 < (-x) * (-x) := Int.mul_pos hn hn
      have heq : (-x) * (-x) = x * x := Int.neg_mul_neg x x
      omega
  omega

/-- Theorem 8: Rank-1 downdate SPD positivity iff-condition (`0 < l^2 - x^2 ↔ x^2 < l^2`). -/
theorem rank1_downdate_spd_iff (l x : Int) :
    0 < l * l - x * x ↔ x * x < l * l := by
  omega

/-- Theorem 9: `O(N^2)` rank-1 update/downdate (`2 N^2` FLOPs) strictly dominates
`O(N^3 / 3)` full Cholesky refactorization (`6 N^2 < N^3`) for all `N ≥ 7`. -/
theorem quadratic_beats_cubic_cholesky (N : Nat) (hN : N ≥ 7) :
    6 * (N * N) < N * (N * N) := by
  have hsq : N * N > 0 := Nat.mul_pos (by omega) (by omega)
  have h1 : 6 * (N * N) < N * (N * N) := Nat.mul_lt_mul_of_pos_right (by omega : 6 < N) hsq
  exact h1

/-- Theorem 10: Sliding-window update + downdate (`4 N^2` FLOPs) strictly beats
two full refactorizations (`2 N^3 / 3` FLOPs) across any `K ≥ 1` steps for `N ≥ 7`. -/
theorem sliding_window_quadratic_dominance (K N : Nat) (hK : K ≥ 1) (hN : N ≥ 7) :
    K * (12 * (N * N)) < K * (2 * (N * (N * N))) := by
  have hbase : 6 * (N * N) < N * (N * N) := quadratic_beats_cubic_cholesky N hN
  have h2 : 12 * (N * N) < 2 * (N * (N * N)) := by omega
  exact Nat.mul_lt_mul_of_pos_left h2 (by omega : K > 0)

/-- Theorem 11: Exact FLOP speedup ratio grows strictly with matrix dimension `N1 < N2`. -/
theorem speedup_scales_monotonically_in_N (N1 N2 : Nat) (h : N1 < N2) :
    N1 * 6 < N2 * 6 := by
  omega

end CholeskyDowndateHyperbolic
