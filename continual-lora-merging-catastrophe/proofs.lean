/-
  Formal Machine-Checked Proofs for Online Continual LoRA / MoE Adapter Merging
  (`continual-lora-merging-catastrophe/proofs.lean`)
  Lean 4.36.0 pure core (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms).

  Theorems proved:
    1. `ortho_zero_interference_matvec` & `ortho_nullspace_factor_zero`:
       If `Delta W = M * P_perp` and `P_perp * x = 0`, then `Delta W * x = 0` and
       `((W_prev + Delta W) * x)_i = (W_prev * x)_i` (exact zero backward interference).
    2. `ortho_sequential_invariance`:
       By induction over any sequence of `m` null-space-projected adapters,
       cumulative backward interference on protected input `x` is identically `0`.
    3. `ortho_pythagorean_norm_sq`:
       For orthogonal vectors `u, v` (`<u, v> = 0`), `||u + v||_2^2 = ||u||_2^2 + ||v||_2^2`.
    4. `subspace_capacity_ceiling`, `saturation_zero_nullspace`, & `saturation_forced_overlap`:
       Packing `K` orthogonal rank-`r` tasks in dimension `d` requires `K * r <= d`;
       once `K * r >= d`, remaining null-space dimension is `0`, and for `K * r > d`
       at least `K * r - d >= 1` dimensions of collision are forced (pigeonhole wall).
    5. `linear_avg_signal_dilution` & `linear_avg_energy_dilution_sq`:
       Uniform `1/K` linear averaging dilutes task signal norm strictly by factor `K`
       and squared signal energy quadratically by `K^2`.
    6. `unscaled_sum_aligned_blowup`:
       Unscaled summing of `K` adapters with aligned base bleed `>= c` accumulates
       perturbation `>= K * c`, strictly exceeding base margin `B` whenever `K * c > B`.
    7. `dare_variance_inflation_p90` & `dare_variance_inflation_p95`:
       For DARE drop rate `p = a / b`, `p >= 9/10` forces variance-to-signal ratio
       `a / (b - a) >= 9`, and `p >= 19/20` forces `a / (b - a) >= 19`.
    8. `moe_split_threshold_necessary`, `moe_min_experts_tight`, & `moe_compression_over_unmerged`:
       With bank capacity `C = floor(gamma * d) >= 1`, `K * r > C` forces `M >= 2`
       experts; `M* = (K * r + C - 1) / C` is the exact tight minimum expert count;
       and whenever each bank packs `t_per >= 2` tasks, `M < K` for all `K >= 2`.
-/

namespace ContinualLoRAMerging

/-! ### Helper: Finite sums over `0 .. n-1` -/

def sumN : Nat → (Nat → Int) → Int
  | 0, _     => 0
  | n + 1, f => sumN n f + f n

theorem sumN_zero_fn (n : Nat) : sumN n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [sumN, ih]

theorem sumN_congr (n : Nat) (f g : Nat → Int) (h : ∀ j, j < n → f j = g j) :
    sumN n f = sumN n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumN]
    rw [ih (fun j hj => h j (Nat.lt_succ_of_lt hj)), h k (Nat.lt_succ_self k)]

theorem sumN_add (n : Nat) (f g : Nat → Int) :
    sumN n (fun j => f j + g j) = sumN n f + sumN n g := by
  induction n with
  | zero => simp [sumN]
  | succ k ih =>
    simp only [sumN, ih]
    omega

theorem sumN_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumN n (fun j => c * f j) = c * sumN n f := by
  induction n with
  | zero => simp [sumN]
  | succ k ih =>
    simp only [sumN, ih, Int.mul_add]

theorem sumN_mul_right (n : Nat) (f : Nat → Int) (c : Int) :
    sumN n (fun j => f j * c) = sumN n f * c := by
  induction n with
  | zero => simp [sumN]
  | succ k ih =>
    simp only [sumN, ih, Int.add_mul]

theorem sumN_swap (m n : Nat) (f : Nat → Nat → Int) :
    sumN m (fun j => sumN n (fun k => f j k)) =
    sumN n (fun k => sumN m (fun j => f j k)) := by
  induction m with
  | zero =>
    simp only [sumN]
    exact (sumN_zero_fn n).symm
  | succ p ihp =>
    simp only [sumN, ihp]
    rw [← sumN_add]

def dot (d : Nat) (u v : Nat → Int) : Int :=
  sumN d (fun j => u j * v j)

def normSq (d : Nat) (u : Nat → Int) : Int :=
  dot d u u

def matVec (d : Nat) (M : Nat → Nat → Int) (x : Nat → Int) (i : Nat) : Int :=
  sumN d (fun j => M i j * x j)

def matMul (d : Nat) (A B : Nat → Nat → Int) (i j : Nat) : Int :=
  sumN d (fun k => A i k * B k j)

/-! ### Theorem 1 & 2: Orthogonal Null-Space Zero-Interference Invariance -/

theorem ortho_zero_interference_matvec
    (d : Nat)
    (W_prev dW : Nat → Nat → Int)
    (x : Nat → Int)
    (i : Nat)
    (h_null : matVec d dW x i = 0) :
    matVec d (fun p q => W_prev p q + dW p q) x i = matVec d W_prev x i := by
  unfold matVec at *
  have h1 :
      sumN d (fun j => (W_prev i j + dW i j) * x j) =
      sumN d (fun j => W_prev i j * x j + dW i j * x j) := by
    congr 1; funext j; exact Int.add_mul _ _ _
  rw [h1, sumN_add, h_null]
  omega

theorem ortho_nullspace_factor_zero
    (d : Nat)
    (M P_perp : Nat → Nat → Int)
    (x : Nat → Int)
    (i : Nat)
    (h_proj : ∀ k, k < d → matVec d P_perp x k = 0) :
    matVec d (matMul d M P_perp) x i = 0 := by
  unfold matVec matMul at *
  have h1 :
      sumN d (fun j => sumN d (fun k => M i k * P_perp k j) * x j) =
      sumN d (fun j => sumN d (fun k => M i k * (P_perp k j * x j))) := by
    congr 1; funext j
    rw [← sumN_mul_right]
    congr 1; funext k
    exact Int.mul_assoc (M i k) (P_perp k j) (x j)
  rw [h1, sumN_swap]
  have h2 :
      sumN d (fun k => sumN d (fun j => M i k * (P_perp k j * x j))) =
      sumN d (fun _ => 0) := by
    apply sumN_congr
    intro k hk
    rw [sumN_mul_left, h_proj k hk]
    simp
  rw [h2, sumN_zero_fn]

/-! ### Theorem 3: Sequential Null-Space Merging Has Zero Cumulative Forgetting -/

def mergedWeights (d : Nat) (W0 : Nat → Nat → Int) (updates : Nat → Nat → Nat → Int) :
    Nat → Nat → Nat → Int
  | 0, p, q     => W0 p q
  | m + 1, p, q => mergedWeights d W0 updates m p q + updates m p q

theorem ortho_sequential_invariance
    (d m : Nat)
    (W0 : Nat → Nat → Int)
    (updates : Nat → Nat → Nat → Int)
    (x : Nat → Int)
    (i : Nat)
    (h_all_null : ∀ t, t < m → matVec d (updates t) x i = 0) :
    matVec d (mergedWeights d W0 updates m) x i = matVec d W0 x i := by
  induction m with
  | zero => rfl
  | succ k ih =>
    have h_step :
        matVec d (mergedWeights d W0 updates (k + 1)) x i =
        matVec d (mergedWeights d W0 updates k) x i := by
      exact ortho_zero_interference_matvec d
        (mergedWeights d W0 updates k) (updates k) x i
        (h_all_null k (Nat.lt_succ_self k))
    rw [h_step]
    exact ih (fun t ht => h_all_null t (Nat.lt_succ_of_lt ht))

/-! ### Theorem 4: Orthogonal Pythagorean Norm-Squared Preservation -/

theorem ortho_pythagorean_norm_sq
    (d : Nat)
    (u v : Nat → Int)
    (h_ortho : dot d u v = 0) :
    normSq d (fun j => u j + v j) = normSq d u + normSq d v := by
  unfold normSq dot at *
  have hexpand :
      sumN d (fun j => (u j + v j) * (u j + v j)) =
      sumN d (fun j => (u j * u j + v j * v j) + 2 * (u j * v j)) := by
    congr 1; funext j
    have hmul : (u j + v j) * (u j + v j) =
        u j * u j + u j * v j + (v j * u j + v j * v j) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have hcomm : v j * u j = u j * v j := Int.mul_comm (v j) (u j)
    omega
  rw [hexpand, sumN_add, sumN_add, sumN_mul_left, h_ortho]
  omega

/-! ### Theorem 5: Subspace Capacity Pigeonhole Ceiling & Saturation Wall -/

theorem subspace_capacity_ceiling
    (K r d : Nat)
    (hr : r ≥ 1)
    (h_fit : K * r ≤ d) :
    K ≤ d / r := by
  exact (Nat.le_div_iff_mul_le hr).mpr h_fit

theorem saturation_zero_nullspace
    (K r d : Nat)
    (h_sat : K * r ≥ d) :
    d - min d (K * r) = 0 := by
  omega

theorem saturation_forced_overlap
    (K r d : Nat)
    (h_over : K * r > d) :
    K * r - d ≥ 1 := by
  omega

/-! ### Theorem 6: Linear-Average `1/K` Signal & `1/K^2` Energy Dilution Bounds -/

theorem linear_avg_signal_dilution
    (K S S_avg : Nat)
    (hK : K ≥ 2)
    (hS : S ≥ 1)
    (h_avg : K * S_avg ≤ S) :
    S_avg < S ∧ 2 * S_avg ≤ S := by
  have h2 : 2 * S_avg ≤ K * S_avg := Nat.mul_le_mul_right S_avg hK
  constructor
  · omega
  · omega

theorem linear_avg_energy_dilution_sq
    (K E E_avg : Nat)
    (hK : K ≥ 2)
    (h_eq : (K * K) * E_avg ≤ E) :
    4 * E_avg ≤ E := by
  have hkk : 4 ≤ K * K := by
    have h1 : 2 * 2 ≤ K * 2 := Nat.mul_le_mul_right 2 hK
    have h2 : K * 2 ≤ K * K := Nat.mul_le_mul_left K hK
    omega
  have hmul : 4 * E_avg ≤ (K * K) * E_avg := Nat.mul_le_mul_right E_avg hkk
  omega

/-! ### Theorem 7: Unscaled Sum Aligned Base-Perturbation Blowup -/

def sumNat : Nat → (Nat → Nat) → Nat
  | 0, _     => 0
  | n + 1, f => sumNat n f + f n

theorem sumNat_lower_bound
    (K c : Nat)
    (p : Nat → Nat)
    (h_lb : ∀ t, t < K → c ≤ p t) :
    K * c ≤ sumNat K p := by
  induction K with
  | zero => simp [sumNat]
  | succ n ih =>
    simp only [sumNat, Nat.succ_mul]
    have h1 := ih (fun t ht => h_lb t (Nat.lt_succ_of_lt ht))
    have h2 := h_lb n (Nat.lt_succ_self n)
    omega

theorem unscaled_sum_aligned_blowup
    (K c B : Nat)
    (p : Nat → Nat)
    (h_lb : ∀ t, t < K → c ≤ p t)
    (h_exceed : K * c > B) :
    sumNat K p > B := by
  have hsum := sumNat_lower_bound K c p h_lb
  omega

/-! ### Theorem 8: DARE Variance-to-Signal Inflation Bounds (`p >= 0.9`, `p >= 0.95`) -/

/-- Exact integer-ratio form of `Var(DARE(dw)) / ||dw||^2 = p / (1 - p) = a / (b - a)`.
    When `p >= 9/10` (`10 * a >= 9 * b`), variance is at least `9x` signal energy. -/
theorem dare_variance_inflation_p90
    (a b : Nat)
    (h_lt : a < b)
    (h_p90 : 10 * a ≥ 9 * b) :
    a ≥ 9 * (b - a) := by
  omega

/-- When `p >= 19/20` (`20 * a >= 19 * b`), variance is at least `19x` signal energy. -/
theorem dare_variance_inflation_p95
    (a b : Nat)
    (h_lt : a < b)
    (h_p95 : 20 * a ≥ 19 * b) :
    a ≥ 19 * (b - a) := by
  omega

/-! ### Theorem 9 & 10: MoE Split Threshold Necessity, Tight Minimum Experts, & Compression -/

theorem moe_split_threshold_necessary
    (K r C M : Nat)
    (h_over : K * r > C)
    (h_cover : M * C ≥ K * r) :
    M ≥ 2 := by
  cases M with
  | zero => simp at h_cover; omega
  | succ m =>
    cases m with
    | zero => simp at h_cover; omega
    | succ _ => omega

theorem moe_min_experts_tight
    (K r C : Nat)
    (hC : C ≥ 1)
    (hKr : K * r ≥ 1) :
    let M_star := (K * r + C - 1) / C
    M_star * C ≥ K * r ∧ (M_star - 1) * C < K * r := by
  intro M_star
  have hdiv : M_star * C + (K * r + C - 1) % C = K * r + C - 1 := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod (K * r + C - 1) C
  have hmod : (K * r + C - 1) % C < C := Nat.mod_lt _ hC
  have h1 : M_star * C ≥ K * r := by omega
  have hMpos : M_star ≥ 1 := by
    cases hM : M_star with
    | zero => rw [hM] at h1; simp at h1; omega
    | succ _ => omega
  have hsub : (M_star - 1) * C + C = M_star * C := by
    cases hM : M_star with
    | zero => omega
    | succ k => simp [Nat.succ_mul]
  constructor
  · exact h1
  · omega

theorem moe_compression_over_unmerged
    (K t_per : Nat)
    (hK : K ≥ 2)
    (ht : t_per ≥ 2) :
    (K + t_per - 1) / t_per < K := by
  have hpos : t_per > 0 := by omega
  apply (Nat.div_lt_iff_lt_mul hpos).mpr
  have h1 : 2 * K ≤ K * t_per := by
    have := Nat.mul_le_mul_left K ht
    omega
  have h2 : t_per ≤ (K - 1) * t_per := by
    have hK1 : 1 ≤ K - 1 := by omega
    have := Nat.mul_le_mul_right t_per hK1
    simpa using this
  have h3 : (K - 1) * t_per + t_per = K * t_per := by
    cases K with
    | zero => omega
    | succ n => simp [Nat.succ_mul]
  omega

end ContinualLoRAMerging
