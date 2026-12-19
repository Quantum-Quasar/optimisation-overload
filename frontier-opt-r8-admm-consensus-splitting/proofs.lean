/-
  ADMM (Alternating Direction Method of Multipliers) Operator Splitting:
  1. Exact L1 Soft-Thresholding Proximal Operator Optimality & Nonexpansiveness.
  2. Primal/Dual Residuals and KKT Stationarity at (r = 0, s = 0).
  3. Cholesky-Cached Linear Solve Amortization: O(d^3) + K*O(d^2) < K*O(d^3).
  4. Distributed Consensus Averaging Optimality: argmin_z ∑(x_i - z)^2 = mean(x_i).

  Pure Lean 4 (`Init` only). Zero `import Mathlib`, zero `sorry`, zero custom `axiom`s.
-/

namespace AdmmOperatorSplitting

/-- Exact integer absolute value. -/
def absI (x : Int) : Int :=
  if 0 ≤ x then x else -x

/-! ### Part 1: Exact L1 Soft-Thresholding Proximal Operator -/

/-- Closed-form soft-thresholding operator `S_κ(v)` for the L1 proximal map. -/
def softThresh (v κ : Int) : Int :=
  if v > κ then v - κ
  else if v < -κ then v + κ
  else 0

/-- Twice the L1 proximal objective `2 * (0.5*(z - v)^2 + κ*|z|) = (z - v)^2 + 2*κ*|z|`. -/
def proxObj2 (v κ z : Int) : Int :=
  (z - v) * (z - v) + 2 * κ * absI z

theorem softThresh_zero_band (v κ : Int) (h1 : -κ ≤ v) (h2 : v ≤ κ) :
    softThresh v κ = 0 := by
  unfold softThresh
  have hnot1 : ¬ (v > κ) := by omega
  have hnot2 : ¬ (v < -κ) := by omega
  simp [hnot1, hnot2]

theorem softThresh_pos_shrink (v κ : Int) (h : v > κ) :
    softThresh v κ = v - κ := by
  unfold softThresh
  simp [h]

theorem softThresh_neg_shrink (v κ : Int) (hκ : 0 ≤ κ) (h : v < -κ) :
    softThresh v κ = v + κ := by
  unfold softThresh
  have hnot1 : ¬ (v > κ) := by omega
  simp [hnot1, h]

theorem softThresh_odd (v κ : Int) (hκ : 0 ≤ κ) :
    softThresh (-v) κ = -softThresh v κ := by
  unfold softThresh
  by_cases h1 : v > κ <;> by_cases h2 : v < -κ <;> simp_all <;> omega

theorem softThresh_abs_le (v κ : Int) (hκ : 0 ≤ κ) :
    absI (softThresh v κ) ≤ absI v := by
  unfold softThresh absI
  by_cases h1 : v > κ <;> by_cases h2 : v < -κ <;> simp_all <;>
    split <;> try split <;> omega

theorem softThresh_nonexpansive (u v κ : Int) (hκ : 0 ≤ κ) :
    absI (softThresh u κ - softThresh v κ) ≤ absI (u - v) := by
  unfold softThresh absI
  grind

private theorem sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -x := by omega
    have hsq : x * x = (-x) * (-x) := by grind
    rw [hsq]
    exact Int.mul_nonneg hneg hneg

/-- **Exact L1 Proximal Optimality:**
    For every `v, z : Int` and `κ ≥ 0`, `softThresh v κ` globally minimizes
    `(z - v)^2 + 2 * κ * |z|`. -/
theorem softThresh_exact_prox_optimality (v κ z : Int) (hκ : 0 ≤ κ) :
    proxObj2 v κ (softThresh v κ) ≤ proxObj2 v κ z := by
  unfold proxObj2 softThresh absI
  by_cases hv1 : v > κ
  · simp only [hv1, ↓reduceIte]
    have hpos : 0 ≤ v - κ := by omega
    simp only [hpos, ↓reduceIte]
    have hsq : 0 ≤ (z - (v - κ)) * (z - (v - κ)) := sq_nonneg (z - (v - κ))
    by_cases hz : 0 ≤ z
    · simp only [hz, ↓reduceIte]; grind
    · simp only [hz, ↓reduceIte]
      have hcross : 0 ≤ 4 * κ * (-z) := Int.mul_nonneg (by omega) (by omega)
      grind
  · by_cases hv2 : v < -κ
    · simp only [hv1, hv2, ↓reduceIte]
      have hneg : ¬ (0 ≤ v + κ) := by omega
      simp only [hneg, ↓reduceIte]
      have hsq : 0 ≤ (z - (v + κ)) * (z - (v + κ)) := sq_nonneg (z - (v + κ))
      by_cases hz : 0 ≤ z
      · simp only [hz, ↓reduceIte]
        have hcross : 0 ≤ 4 * κ * z := Int.mul_nonneg (by omega) hz
        grind
      · simp only [hz, ↓reduceIte]; grind
    · simp only [hv1, hv2, ↓reduceIte]
      have hsqz : 0 ≤ z * z := sq_nonneg z
      by_cases hz : 0 ≤ z
      · simp only [hz, ↓reduceIte]
        have hlin : 0 ≤ 2 * (κ - v) * z := Int.mul_nonneg (by omega) hz
        grind
      · simp only [hz, ↓reduceIte]
        have hlin : 0 ≤ 2 * (κ + v) * (-z) := Int.mul_nonneg (by omega) (by omega)
        grind

/-! ### Part 2: Primal/Dual Residuals and KKT Optimality -/

def primalRes (x z : Int) : Int := x - z
def dualRes (ρ zNew zOld : Int) : Int := ρ * (zNew - zOld)

theorem primal_residual_zero_iff (x z : Int) :
    primalRes x z = 0 ↔ x = z := by
  unfold primalRes; omega

theorem dual_residual_zero_iff (ρ zNew zOld : Int) (hρ : ρ ≠ 0) :
    dualRes ρ zNew zOld = 0 ↔ zNew = zOld := by
  unfold dualRes
  constructor
  · intro h
    cases Int.mul_eq_zero.mp h with
    | inl hp => exact absurd hp hρ
    | inr hd => omega
  · intro h; subst h; simp

/-- **KKT Optimality at Zero Residuals:**
    When primal residual `r = x - z = 0` and dual residual `s = ρ*(z - z_old) = 0` (`ρ ≠ 0`),
    with x-update stationarity `gradF + u = 0` and z-update stationarity `subgradG - u = 0`,
    `(x, z)` satisfies exact primal feasibility `x = z` and KKT stationarity `gradF + subgradG = 0`. -/
theorem admm_kkt_optimality_at_zero_residuals
    (x z zOld ρ u gradF subgradG : Int)
    (hρ : ρ ≠ 0)
    (hr : primalRes x z = 0)
    (hs : dualRes ρ z zOld = 0)
    (hx : gradF + u = 0)
    (hz : subgradG - u = 0) :
    x = z ∧ z = zOld ∧ gradF + subgradG = 0 := by
  have hxz : x = z := (primal_residual_zero_iff x z).mp hr
  have hzz : z = zOld := (dual_residual_zero_iff ρ z zOld hρ).mp hs
  exact ⟨hxz, hzz, by omega⟩

/-! ### Part 3: Cholesky Cache Amortization (`O(d^3) + K*O(d^2)` vs `K*O(d^3)`) -/

def cachedCholeskyCost (d K : Nat) : Nat :=
  d * d * d + K * (2 * d * d)

def uncachedSolveCost (d K : Nat) : Nat :=
  K * (d * d * d + 2 * d * d)

/-- Cached Cholesky strictly beats uncached per-iteration solves for every `d ≥ 1, K ≥ 2`. -/
theorem cholesky_cached_beats_uncached (d K : Nat) (hd : 1 ≤ d) (hK : 2 ≤ K) :
    cachedCholeskyCost d K < uncachedSolveCost d K := by
  unfold cachedCholeskyCost uncachedSolveCost
  rw [Nat.mul_add]
  have hd3 : 0 < d * d * d := Nat.mul_pos (Nat.mul_pos hd hd) hd
  have hmul : d * d * d < K * (d * d * d) := by
    calc d * d * d = 1 * (d * d * d) := (Nat.one_mul _).symm
      _ < K * (d * d * d) := Nat.mul_lt_mul_of_pos_right (by omega) hd3
  omega

/-- Exact FLOP savings: caching eliminates `(K - 1) * d^3` cubic factorizations. -/
theorem cholesky_amortized_savings_exact (d K : Nat) (hK : 1 ≤ K) :
    uncachedSolveCost d K - cachedCholeskyCost d K = (K - 1) * (d * d * d) := by
  unfold uncachedSolveCost cachedCholeskyCost
  rw [Nat.mul_add, Nat.sub_mul, Nat.one_mul]
  have hle : d * d * d ≤ K * (d * d * d) := by
    calc d * d * d = 1 * (d * d * d) := (Nat.one_mul _).symm
      _ ≤ K * (d * d * d) := Nat.mul_le_mul_right _ hK
  omega

/-- For `d ≥ 3` and `K ≥ 4`, total cached cost `d^3 + 2 K d^2` is strictly less than
    even the bare uncached factorization cost `K * d^3` alone. -/
theorem cholesky_cached_lt_K_factorizations (d K : Nat) (hd : 3 ≤ d) (hK : 4 ≤ K) :
    cachedCholeskyCost d K < K * (d * d * d) := by
  unfold cachedCholeskyCost
  have hd2 : 0 < d * d := Nat.mul_pos (by omega) (by omega)
  have hcoeff : 2 * K < (K - 1) * d := by
    have : (K - 1) * 3 ≤ (K - 1) * d := Nat.mul_le_mul_left _ hd
    omega
  have hmain : (2 * K) * (d * d) < ((K - 1) * d) * (d * d) :=
    Nat.mul_lt_mul_of_pos_right hcoeff hd2
  have h1 : (K - 1) * (d * d * d) = ((K - 1) * d) * (d * d) := by grind
  have h2k : K * (2 * d * d) = (2 * K) * (d * d) := by grind
  have hsplit : K * (d * d * d) = d * d * d + (K - 1) * (d * d * d) := by
    have hk1 : K = 1 + (K - 1) := by omega
    conv => lhs; rw [hk1, Nat.add_mul, Nat.one_mul]
  rw [h2k, hsplit, h1]
  omega

/-! ### Part 4: Distributed Consensus Averaging Optimality -/

def sumFin : (P : Nat) → (Fin P → Int) → Int
  | 0, _ => 0
  | P + 1, f => f 0 + sumFin P (fun i => f i.succ)

def sqDistSum (P : Nat) (x : Fin P → Int) (z : Int) : Int :=
  sumFin P (fun i => (x i - z) * (x i - z))

theorem sumFin_add (P : Nat) (f g : Fin P → Int) :
    sumFin P (fun i => f i + g i) = sumFin P f + sumFin P g := by
  induction P with
  | zero => rfl
  | succ P ih =>
    simp only [sumFin, ih]; omega

theorem sumFin_const (P : Nat) (c : Int) :
    sumFin P (fun _ => c) = Int.ofNat P * c := by
  induction P with
  | zero => simp [sumFin]
  | succ P ih =>
    simp only [sumFin, ih]
    have hsucc : Int.ofNat (P + 1) = Int.ofNat P + 1 := rfl
    rw [hsucc, Int.add_mul, Int.one_mul]; omega

theorem sumFin_mul_right (P : Nat) (f : Fin P → Int) (c : Int) :
    sumFin P (fun i => f i * c) = sumFin P f * c := by
  induction P with
  | zero => simp [sumFin]
  | succ P ih =>
    simp only [sumFin, ih, Int.add_mul]

/-- **Parallel-Axis / Bias-Variance Consensus Identity:**
    When `m` is the exact consensus mean (`P * m = ∑ x_i`), the quadratic disagreement
    at any candidate `z` decomposes cleanly as `sqDistSum P x m + P * (m - z)^2`. -/
theorem consensus_parallel_axis_identity (P : Nat) (x : Fin P → Int) (m z : Int)
    (hmean : Int.ofNat P * m = sumFin P x) :
    sqDistSum P x z = sqDistSum P x m + Int.ofNat P * ((m - z) * (m - z)) := by
  unfold sqDistSum
  have hexpand : ∀ i : Fin P,
      (x i - z) * (x i - z) =
      ((x i - m) * (x i - m) + (m - z) * (m - z)) + (x i - m) * (2 * (m - z)) := by
    intro i; grind
  have hfun : (fun i => (x i - z) * (x i - z)) =
      (fun i => ((x i - m) * (x i - m) + (m - z) * (m - z)) + (x i - m) * (2 * (m - z))) := by
    funext i; exact hexpand i
  rw [hfun, sumFin_add, sumFin_add, sumFin_const, sumFin_mul_right]
  have hzero : sumFin P (fun i => x i - m) = 0 := by
    have hsub : (fun i => x i - m) = (fun i => x i + (-m)) := by funext i; omega
    rw [hsub, sumFin_add, sumFin_const, ← hmean, Int.mul_neg]
    omega
  rw [hzero, Int.zero_mul, Int.add_zero]

/-- **Distributed Consensus Averaging Optimality:**
    The mean `m` globally minimizes `∑_i (x_i - z)^2` over all `z : Int`. -/
theorem consensus_mean_exact_minimizer (P : Nat) (x : Fin P → Int) (m z : Int)
    (hmean : Int.ofNat P * m = sumFin P x) :
    sqDistSum P x m ≤ sqDistSum P x z := by
  rw [consensus_parallel_axis_identity P x m z hmean]
  have hP : 0 ≤ Int.ofNat P := Int.natCast_nonneg P
  have hsq : 0 ≤ (m - z) * (m - z) := sq_nonneg (m - z)
  have hprod : 0 ≤ Int.ofNat P * ((m - z) * (m - z)) := Int.mul_nonneg hP hsq
  omega

end AdmmOperatorSplitting
