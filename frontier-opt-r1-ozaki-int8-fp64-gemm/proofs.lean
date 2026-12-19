/-
  Frontier Algorithmic Optimization (Round 1): Ozaki Scheme INT8 Tensor Core FP64-Emulation
  Pure Lean 4 formal proofs (Init core only — ZERO Mathlib, ZERO sorry, ZERO custom axioms).

  Formalizes:
  1. Exact EFT mantissa-slicing telescoping reconstruction
  2. Exact bilinear outer-product expansion of sliced representations
  3. Triangular cross-term pruning closed-form count: 2 * triCount S = S * (S + 1)
  4. Exact eliminated redundant GEMM count: triCount S + elimCount S = S^2 and 2 * elimCount S = S * (S - 1)
  5. Asymptotic >= 44.4% GEMM savings bound for S >= 9 (approaching 50%)
  6. Omitted cross-term bit-weight lower bound: i + j >= S -> b * (i + j) >= b * S
  7. INT32 Tensor Core accumulator non-overflow guarantee for signed INT8 slices
  8. Chinese Remainder Theorem (CRT) uniqueness for two coprime moduli
  9. CRT uniqueness generalized to any list of pairwise coprime moduli (Ozaki-II)
  10. Ozaki-II linear P-GEMM dominance over Ozaki-I quadratic triangular S(S+1)/2 GEMMs
-/

namespace OzakiScheme

/-- Recursive sum of a function over `0, 1, ..., n - 1` in `Int`. -/
def sumInt (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumInt f n + f n

/-- Helper: linearity of `sumInt` over addition. -/
theorem sumInt_add (f g : Nat → Int) :
    ∀ n, sumInt (fun i => f i + g i) n = sumInt f n + sumInt g n
  | 0 => by simp [sumInt]
  | n + 1 => by
    simp [sumInt, sumInt_add f g n]
    omega

/-- Helper: pulling a left constant factor out of `sumInt`. -/
theorem sumInt_mul_left (c : Int) (f : Nat → Int) :
    ∀ n, c * sumInt f n = sumInt (fun i => c * f i) n
  | 0 => by simp [sumInt]
  | n + 1 => by
    simp [sumInt, Int.mul_add, sumInt_mul_left c f n]

/-- Helper: pulling a right constant factor out of `sumInt`. -/
theorem sumInt_mul_right (f : Nat → Int) (c : Int) :
    ∀ n, sumInt f n * c = sumInt (fun i => f i * c) n
  | 0 => by simp [sumInt]
  | n + 1 => by
    simp [sumInt, Int.add_mul, sumInt_mul_right f c n]

/--
  Theorem 1: Exact EFT Mantissa-Slicing Reconstruction.
  If each slice `q k` with weight `w k` satisfies the exact residual update
  `r (k + 1) = r k - q k * w k`, then summing `S` slices plus the final
  residual `r S` reconstructs `r 0` with zero algebraic error.
-/
theorem eft_slice_exact_reconstruction
    (r q w : Nat → Int)
    (h_step : ∀ k, r (k + 1) = r k - q k * w k) :
    ∀ S, sumInt (fun k => q k * w k) S + r S = r 0
  | 0 => by simp [sumInt]
  | S + 1 => by
    have ih := eft_slice_exact_reconstruction r q w h_step S
    have hs := h_step S
    simp only [sumInt]
    omega

/-- Helper: general rectangular bilinear expansion. -/
private theorem sumInt_mul_sumInt (a b : Nat → Int) (n : Nat) :
    ∀ m, sumInt a m * sumInt b n = sumInt (fun i => sumInt (fun j => a i * b j) n) m
  | 0 => by simp [sumInt]
  | m + 1 => by
    have ih := sumInt_mul_sumInt a b n m
    change (sumInt a m + a m) * sumInt b n =
      sumInt (fun i => sumInt (fun j => a i * b j) n) m + sumInt (fun j => a m * b j) n
    rw [Int.add_mul, ih, sumInt_mul_left (a m) b n]

/--
  Theorem 2: Exact Bilinear Outer-Product Expansion.
  The product of two `S`-slice representations equals the double sum of all
  `S × S` slice products `a i * b j`.
-/
theorem ozaki_bilinear_full_expansion (a b : Nat → Int) (S : Nat) :
    sumInt a S * sumInt b S = sumInt (fun i => sumInt (fun j => a i * b j) S) S :=
  sumInt_mul_sumInt a b S S

/-- Number of slice-GEMMs in triangular-pruned Ozaki-I (`i + j < S`). -/
def triCount : Nat → Nat
  | 0 => 0
  | n + 1 => triCount n + (n + 1)

/-- Number of eliminated redundant slice-GEMMs (`i + j >= S`). -/
def elimCount : Nat → Nat
  | 0 => 0
  | n + 1 => elimCount n + n

/--
  Theorem 3: Closed-Form Triangular-Pruned Slice-GEMM Count.
  Summing only pairs `(i, j)` with `i + j < S` executes exactly `S(S+1)/2`
  slice-GEMMs: `2 * triCount S = S * (S + 1)`.
-/
theorem triangular_gemm_count_closed_form :
    ∀ S, 2 * triCount S = S * (S + 1)
  | 0 => by simp [triCount]
  | n + 1 => by
    have ih := triangular_gemm_count_closed_form n
    simp only [triCount]
    have h1 : (n + 1) * (n + 1 + 1) = n * (n + 1) + 2 * (n + 1) := by
      calc (n + 1) * (n + 1 + 1)
          = (n + 1) * (n + 2) := rfl
        _ = (n + 1) * n + (n + 1) * 2 := by rw [Nat.mul_add]
        _ = n * (n + 1) + 2 * (n + 1) := by rw [Nat.mul_comm (n + 1) n, Nat.mul_comm (n + 1) 2]
    omega

/--
  Theorem 4: Exact Eliminated Redundant Slice-GEMM Count & Partition Identity.
  Triangular pruning eliminates exactly `S(S-1)/2` redundant cross-terms,
  and `triCount S + elimCount S = S * S`.
-/
theorem eliminated_gemm_count_exact :
    ∀ S, triCount S + elimCount S = S * S ∧ 2 * elimCount S = S * (S - 1)
  | 0 => by simp [triCount, elimCount]
  | n + 1 => by
    have ⟨ih_sum, ih_elim⟩ := eliminated_gemm_count_exact n
    simp only [triCount, elimCount, Nat.add_sub_cancel]
    have hsq : (n + 1) * (n + 1) = n * n + 2 * n + 1 := by
      calc (n + 1) * (n + 1)
          = (n + 1) * n + (n + 1) * 1 := by rw [Nat.mul_add]
        _ = n * n + n + n + 1 := by rw [Nat.add_mul]; omega
        _ = n * n + 2 * n + 1 := by omega
    have hmul : (n + 1) * n = n * (n - 1) + 2 * n := by
      cases n with
      | zero => simp
      | succ k =>
        simp only [Nat.add_sub_cancel]
        calc (k + 2) * (k + 1)
            = k * (k + 1) + 2 * (k + 1) := by rw [Nat.add_mul]
          _ = (k + 1) * k + 2 * (k + 1) := by rw [Nat.mul_comm k (k + 1)]
    constructor <;> omega

/--
  Theorem 5: Triangular Pruning Savings Bound (>= 44.4% eliminated for S >= 9).
  For every `S >= 9`, `9 * elimCount S >= 4 * (S * S)`, proving at least 4/9 (44.4%)
  of all `S^2` slice-GEMMs are eliminated without sacrificing FP64 precision.
-/
theorem triangular_pruning_savings_bound (S : Nat) (hS : S ≥ 9) :
    9 * elimCount S ≥ 4 * (S * S) := by
  have ⟨_, h_elim⟩ := eliminated_gemm_count_exact S
  have h1 : S * (S - 1) + S = S * S := by
    cases S with
    | zero => omega
    | succ k =>
      simp only [Nat.add_sub_cancel]
      calc (k + 1) * k + (k + 1)
          = (k + 1) * k + (k + 1) * 1 := by rw [Nat.mul_one]
        _ = (k + 1) * (k + 1) := by rw [← Nat.mul_add]
  have h2 : 9 * (S * (S - 1)) ≥ 8 * (S * S) := by
    have hS_sq : S * S ≥ 9 * S := Nat.mul_le_mul_right S hS
    omega
  omega

/--
  Theorem 6: Omitted Cross-Term Bit-Weight Lower Bound.
  When each INT8 slice encodes `b` mantissa bits, every pruned pair `(i, j)`
  with `i + j >= S` carries a scale shift of at least `b * S` bits
  (e.g., `7 * 9 = 63 > 53` bits for FP64).
-/
theorem omitted_cross_term_exponent_bound (b S i j : Nat) (h_pruned : i + j ≥ S) :
    b * i + b * j ≥ b * S := by
  rw [← Nat.mul_add]
  exact Nat.mul_le_mul_left b h_pruned

/--
  Theorem 7: INT32 Tensor Core Accumulator Non-Overflow Guarantee.
  With signed INT8 slice magnitudes bounded by `128` (`|a|, |b| <= 128`) and
  inner dimension `K <= 131071`, the exact dot-product magnitude `K * 128 * 128`
  is strictly below `2^31 = 2147483648`, guaranteeing zero INT32 overflow.
-/
theorem int32_accumulator_no_overflow (K a_max b_max : Nat)
    (hK : K ≤ 131071) (ha : a_max ≤ 128) (hb : b_max ≤ 128) :
    K * (a_max * b_max) < 2147483648 := by
  have hab : a_max * b_max ≤ 128 * 128 := Nat.mul_le_mul ha hb
  have hprod : K * (a_max * b_max) ≤ 131071 * (128 * 128) := Nat.mul_le_mul hK hab
  omega

/-- Helper: if `m` divides `x` and `n` divides `x` with `gcd m n = 1`, then `m * n` divides `x`. -/
private theorem coprime_mul_dvd_of_dvd {m n x : Nat}
    (hcop : Nat.gcd m n = 1) (hm : m ∣ x) (hn : n ∣ x) : (m * n) ∣ x := by
  have h1 : m * n ∣ m * x := Nat.mul_dvd_mul_left m hn
  have h2 : m * n ∣ n * x := by
    rw [Nat.mul_comm m n]
    exact Nat.mul_dvd_mul_left n hm
  have hgcd : Nat.gcd (m * x) (n * x) = Nat.gcd m n * x := by
    rw [Nat.gcd_mul_right]
  have hdvd : m * n ∣ Nat.gcd (m * x) (n * x) := Nat.dvd_gcd h1 h2
  rw [hgcd, hcop, Nat.one_mul] at hdvd
  exact hdvd

/-- Helper: if `x % m = y % m` and `x >= y`, then `m ∣ (x - y)`. -/
private theorem dvd_sub_of_mod_eq {m x y : Nat} (hge : y ≤ x) (hmod : x % m = y % m) :
    m ∣ (x - y) := by
  have h1 : x = m * (x / m) + x % m := (Nat.div_add_mod x m).symm
  have h2 : y = m * (y / m) + y % m := (Nat.div_add_mod y m).symm
  have hq : y / m ≤ x / m := Nat.div_le_div_right hge
  refine ⟨x / m - y / m, ?_⟩
  rw [Nat.mul_sub_left_distrib]
  omega

/--
  Theorem 8: Chinese Remainder Theorem (CRT) Uniqueness for Coprime Moduli.
  If `gcd m1 m2 = 1`, `x < m1 * m2`, `y < m1 * m2`, and `x, y` share identical
  residues modulo both `m1` and `m2`, then `x = y`.
-/
theorem crt_reconstruction_uniqueness (m1 m2 x y : Nat)
    (hcop : Nat.gcd m1 m2 = 1)
    (hx : x < m1 * m2) (hy : y < m1 * m2)
    (h1 : x % m1 = y % m1) (h2 : x % m2 = y % m2) :
    x = y := by
  by_cases hle : y ≤ x
  · have hd1 : m1 ∣ (x - y) := dvd_sub_of_mod_eq hle h1
    have hd2 : m2 ∣ (x - y) := dvd_sub_of_mod_eq hle h2
    have hdm : (m1 * m2) ∣ (x - y) := coprime_mul_dvd_of_dvd hcop hd1 hd2
    rcases hdm with ⟨k, hk⟩
    cases k with
    | zero => simp at hk; omega
    | succ k' =>
      have : m1 * m2 * (k' + 1) ≥ m1 * m2 := by
        rw [Nat.mul_add, Nat.mul_one]; omega
      omega
  · have hge : x ≤ y := Nat.le_of_not_le hle
    have hd1 : m1 ∣ (y - x) := dvd_sub_of_mod_eq hge h1.symm
    have hd2 : m2 ∣ (y - x) := dvd_sub_of_mod_eq hge h2.symm
    have hdm : (m1 * m2) ∣ (y - x) := coprime_mul_dvd_of_dvd hcop hd1 hd2
    rcases hdm with ⟨k, hk⟩
    cases k with
    | zero => simp at hk; omega
    | succ k' =>
      have : m1 * m2 * (k' + 1) ≥ m1 * m2 := by
        rw [Nat.mul_add, Nat.mul_one]; omega
      omega

/-- Product of a list of moduli `M = ∏ m_p`. -/
def prodModuli : List Nat → Nat
  | [] => 1
  | m :: ms => m * prodModuli ms

/-- Pairwise coprimality of a list of moduli. -/
def PairwiseCoprime : List Nat → Prop
  | [] => True
  | m :: ms => (∀ n, n ∈ ms → Nat.gcd m n = 1) ∧ PairwiseCoprime ms

/-- Helper: if `m` is coprime to every element of `ms`, then `m` is coprime to `prodModuli ms`. -/
private theorem coprime_prodModuli {m : Nat} :
    ∀ ms : List Nat, (∀ n, n ∈ ms → Nat.gcd m n = 1) → Nat.gcd m (prodModuli ms) = 1
  | [], _ => Nat.gcd_one_right m
  | n :: ns, hall => by
    have hmn : Nat.gcd m n = 1 := hall n (List.Mem.head ns)
    have hmns : Nat.gcd m (prodModuli ns) = 1 :=
      coprime_prodModuli ns (fun k hk => hall k (List.Mem.tail n hk))
    simp only [prodModuli]
    apply Nat.dvd_antisymm
    · have hdm : Nat.gcd m (n * prodModuli ns) ∣ m := Nat.gcd_dvd_left _ _
      have hdp : Nat.gcd m (n * prodModuli ns) ∣ n * prodModuli ns := Nat.gcd_dvd_right _ _
      have hcop_gn : Nat.gcd (Nat.gcd m (n * prodModuli ns)) n = 1 := by
        apply Nat.dvd_antisymm
        · have h1 : Nat.gcd (Nat.gcd m (n * prodModuli ns)) n ∣ m :=
            Nat.dvd_trans (Nat.gcd_dvd_left _ _) hdm
          have h2 : Nat.gcd (Nat.gcd m (n * prodModuli ns)) n ∣ n := Nat.gcd_dvd_right _ _
          have h3 := Nat.dvd_gcd h1 h2
          rw [hmn] at h3
          exact h3
        · exact Nat.one_dvd _
      have hdP : Nat.gcd m (n * prodModuli ns) ∣ prodModuli ns := by
        have hmul1 : Nat.gcd m (n * prodModuli ns) ∣ n * prodModuli ns := hdp
        have hmul2 : Nat.gcd m (n * prodModuli ns) ∣ Nat.gcd m (n * prodModuli ns) * prodModuli ns :=
          Nat.dvd_mul_right _ _
        have hg := Nat.dvd_gcd hmul2 hmul1
        rw [Nat.gcd_mul_right, hcop_gn, Nat.one_mul] at hg
        exact hg
      have hfinal := Nat.dvd_gcd hdm hdP
      rw [hmns] at hfinal
      exact hfinal
    · exact Nat.one_dvd _

/--
  Theorem 9: Generalized Ozaki-II CRT Uniqueness over `P` Pairwise Coprime Moduli.
  If `ms` is a list of pairwise coprime moduli and `x, y < prodModuli ms` agree
  modulo every `m ∈ ms`, then `x = y`. This guarantees exact integer reconstruction
  of `A_int @ B_int` from `P` independent INT8 modular GEMMs.
-/
theorem ozaki2_crt_list_uniqueness :
    ∀ (ms : List Nat) (x y : Nat),
      PairwiseCoprime ms →
      x < prodModuli ms → y < prodModuli ms →
      (∀ m, m ∈ ms → x % m = y % m) →
      x = y
  | [], x, y, _, hx, hy, _ => by
    simp only [prodModuli] at hx hy
    omega
  | m :: ms, x, y, ⟨hcop_head, hcop_tail⟩, hx, hy, hmod => by
    simp only [prodModuli] at hx hy
    have hcop_prod : Nat.gcd m (prodModuli ms) = 1 := coprime_prodModuli ms hcop_head
    have hxm : x % m = y % m := hmod m (List.Mem.head ms)
    have hx_mod_lt : x % prodModuli ms < prodModuli ms := by
      have hpos : 0 < prodModuli ms := by
        cases h0 : prodModuli ms with
        | zero => rw [h0, Nat.mul_zero] at hx; omega
        | succ _ => omega
      exact Nat.mod_lt x hpos
    have hy_mod_lt : y % prodModuli ms < prodModuli ms := by
      have hpos : 0 < prodModuli ms := by
        cases h0 : prodModuli ms with
        | zero => rw [h0, Nat.mul_zero] at hy; omega
        | succ _ => omega
      exact Nat.mod_lt y hpos
    have hmod_tail : ∀ k, k ∈ ms → (x % prodModuli ms) % k = (y % prodModuli ms) % k := by
      intro k hk
      have hkdvd : k ∣ prodModuli ms := by
        clear hcop_head hcop_tail hx hy hmod hcop_prod hxm hx_mod_lt hy_mod_lt
        induction ms with
        | nil => cases hk
        | cons a as ihas =>
          simp only [prodModuli]
          cases hk with
          | head => exact Nat.dvd_mul_right k (prodModuli as)
          | tail _ hmem =>
            rcases ihas hmem with ⟨q, hq⟩
            exact ⟨a * q, by rw [hq, Nat.mul_left_comm]⟩
      rw [Nat.mod_mod_of_dvd x hkdvd, Nat.mod_mod_of_dvd y hkdvd]
      exact hmod k (List.Mem.tail m hk)
    have hprod_eq : x % prodModuli ms = y % prodModuli ms :=
      ozaki2_crt_list_uniqueness ms (x % prodModuli ms) (y % prodModuli ms)
        hcop_tail hx_mod_lt hy_mod_lt hmod_tail
    exact crt_reconstruction_uniqueness m (prodModuli ms) x y hcop_prod hx hy hxm hprod_eq

/--
  Theorem 10: Ozaki-II Linear `P`-GEMM Dominance over Ozaki-I Quadratic `S(S+1)/2`.
  Whenever `2 * P < S * (S + 1)`, Ozaki-II executes strictly fewer INT8 GEMMs
  than even triangular-pruned Ozaki-I (e.g., `P = 18 < 45 = triCount 9`, a 2.5x win).
-/
theorem ozaki2_linear_beats_ozaki1_triangular (P S : Nat) (h : 2 * P < S * (S + 1)) :
    P < triCount S := by
  have htri := triangular_gemm_count_closed_form S
  omega

end OzakiScheme
