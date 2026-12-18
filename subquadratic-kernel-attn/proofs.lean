/-!
# Machine-Checked Lean 4 Proofs for `subquadratic-kernel-attn`
Pure Lean 4 core (`Init` only — ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s).

Formalizes 7 core mathematical theorems underlying the `subquadratic-kernel-attn` lab:
  1. `linear_attn_prefix_factorization` — Exact associative prefix-sum factorization
  2. `subquadratic_flop_crossover`      — Exact FLOP crossover `c * L * d * r < L^2 * d ↔ c * r < L`
  3. `hardware_wallclock_crossover`     — Tensor-Core utilization-adjusted wall-clock crossover `L* = α * c * r`
  4. `positive_feature_convex_bounds`   — Convex-hull preservation for non-negative feature maps
  5. `fmm_near_far_exact_decomposition` — Exact Near-Field + Far-Field FMM partition additivity
  6. `cauchy_schwarz_envelope_soundness`— Zero-false-negative needle pruning soundness for SA-FMM-Attn
  7. `uniform_spike_dilution_bound`     — Exact O(M / L) needle dilution ceiling for bounded-ratio maps
-/

namespace SubquadraticKernelAttn

/-! ## Helper Definitions -/

def sumInt : List Int → Int
  | [] => 0
  | x :: xs => x + sumInt xs

def weightedSum : List (Int × Int) → Int
  | [] => 0
  | (w, v) :: rest => w * v + weightedSum rest

def weightTotal : List (Int × Int) → Int
  | [] => 0
  | (w, _) :: rest => w + weightTotal rest

def unfactorizedLinearAttn (q : Int) : List (Int × Int) → Int
  | [] => 0
  | (k, v) :: rest => (q * k) * v + unfactorizedLinearAttn q rest

def factorizedKVState : List (Int × Int) → Int
  | [] => 0
  | (k, v) :: rest => k * v + factorizedKVState rest

/-! ## Theorem 1: Exact Associative Prefix-Sum Factorization of Linear/Kernel Attention -/

theorem linear_attn_prefix_factorization (q : Int) (kvs : List (Int × Int)) :
    unfactorizedLinearAttn q kvs = q * factorizedKVState kvs := by
  induction kvs with
  | nil =>
    simp [unfactorizedLinearAttn, factorizedKVState]
  | cons kv rest ih =>
    rcases kv with ⟨k, v⟩
    simp only [unfactorizedLinearAttn, factorizedKVState, ih]
    rw [Int.mul_add, Int.mul_assoc]

/-! ## Theorem 2: Exact FLOP Dominance Crossover `L* = c * r` -/

theorem subquadratic_flop_crossover (L d r c : Nat) (hL : 0 < L) (hd : 0 < d) :
    c * L * d * r < L * L * d ↔ c * r < L := by
  have hLd : 0 < L * d := Nat.mul_pos hL hd
  have h1 : c * L * d * r = (c * r) * (L * d) := by
    have a1 : c * L * d * r = c * (L * d) * r := by rw [Nat.mul_assoc c L d]
    rw [a1, Nat.mul_right_comm c (L * d) r]
  have h2 : L * L * d = L * (L * d) := by
    rw [Nat.mul_assoc L L d]
  rw [h1, h2]
  constructor
  · intro h
    exact Nat.lt_of_mul_lt_mul_right h
  · intro h
    exact Nat.mul_lt_mul_of_pos_right h hLd

/-! ## Theorem 3: Tensor-Core Utilization-Adjusted Wall-Clock Crossover `L* = α * c * r` -/

theorem hardware_wallclock_crossover (L d r c α : Nat) (hL : 0 < L) (hd : 0 < d) :
    α * (c * L * d * r) < L * L * d ↔ α * c * r < L := by
  have hLd : 0 < L * d := Nat.mul_pos hL hd
  have h_inner : c * L * d * r = (c * r) * (L * d) := by
    have a1 : c * L * d * r = c * (L * d) * r := by rw [Nat.mul_assoc c L d]
    rw [a1, Nat.mul_right_comm c (L * d) r]
  have h1 : α * (c * L * d * r) = (α * c * r) * (L * d) := by
    rw [h_inner, ← Nat.mul_assoc α (c * r) (L * d), ← Nat.mul_assoc α c r]
  have h2 : L * L * d = L * (L * d) := by
    rw [Nat.mul_assoc L L d]
  rw [h1, h2]
  constructor
  · intro h
    exact Nat.lt_of_mul_lt_mul_right h
  · intro h
    exact Nat.mul_lt_mul_of_pos_right h hLd

/-! ## Theorem 4: Non-Negativity & Convex-Hull Preservation of Positive Feature Maps -/

theorem positive_feature_convex_bounds (a b : Int) (pairs : List (Int × Int))
    (hw : ∀ p ∈ pairs, 0 ≤ p.1)
    (hv : ∀ p ∈ pairs, a ≤ p.2 ∧ p.2 ≤ b) :
    a * weightTotal pairs ≤ weightedSum pairs ∧
    weightedSum pairs ≤ b * weightTotal pairs := by
  induction pairs with
  | nil =>
    simp [weightTotal, weightedSum]
  | cons p rest ih =>
    rcases p with ⟨w, v⟩
    have hw_head : 0 ≤ w := hw (w, v) (List.Mem.head rest)
    have hv_head : a ≤ v ∧ v ≤ b := hv (w, v) (List.Mem.head rest)
    have hw_tail : ∀ q ∈ rest, 0 ≤ q.1 := fun q hq => hw q (List.Mem.tail (w, v) hq)
    have hv_tail : ∀ q ∈ rest, a ≤ q.2 ∧ q.2 ≤ b := fun q hq => hv q (List.Mem.tail (w, v) hq)
    obtain ⟨ih_lo, ih_hi⟩ := ih hw_tail hv_tail
    simp only [weightTotal, weightedSum]
    rw [Int.mul_add, Int.mul_add]
    have h_lo_head : a * w ≤ w * v := by
      rw [Int.mul_comm a w]
      exact Int.mul_le_mul_of_nonneg_left hv_head.1 hw_head
    have h_hi_head : w * v ≤ b * w := by
      rw [Int.mul_comm b w]
      exact Int.mul_le_mul_of_nonneg_left hv_head.2 hw_head
    exact ⟨Int.add_le_add h_lo_head ih_lo, Int.add_le_add h_hi_head ih_hi⟩

/-! ## Theorem 5: Exact Near-Field + Far-Field FMM Partition Decomposition Identity -/

theorem fmm_near_far_exact_decomposition {α : Type} (isNear : α → Bool) (f : α → Int)
    (xs : List α) :
    sumInt (xs.map f) =
      sumInt ((xs.filter isNear).map f) +
      sumInt ((xs.filter (fun x => !isNear x)).map f) := by
  induction xs with
  | nil =>
    simp [sumInt]
  | cons x rest ih =>
    cases h : isNear x
    · simp only [List.map_cons, sumInt, List.filter_cons, h, Bool.not_false,
                 Bool.false_eq_true, ↓reduceIte]
      rw [ih]
      omega
    · simp only [List.map_cons, sumInt, List.filter_cons, h, Bool.not_true,
                 Bool.false_eq_true, ↓reduceIte]
      rw [ih]
      omega

/-! ## Theorem 6: Cauchy-Schwarz Upper-Envelope Soundness (Zero False-Negative Needle Pruning) -/

theorem cauchy_schwarz_envelope_soundness {α : Type}
    (score : α → Int) (cluster : List α) (upperBound threshold : Int)
    (h_env : ∀ k ∈ cluster, score k ≤ upperBound)
    (h_prune : upperBound < threshold) :
    ∀ k ∈ cluster, score k < threshold := by
  intro k hk
  have h1 : score k ≤ upperBound := h_env k hk
  omega

/-! ## Theorem 7: Bounded-Ratio Spike Dilution Ceiling (Low-Rank NIAH Bottleneck) -/

theorem uniform_spike_dilution_bound (w_needle w_bg n M : Nat)
    (h_ratio : w_needle ≤ M * w_bg) :
    w_needle * (n + M) ≤ M * (w_needle + n * w_bg) := by
  have h1 : w_needle * (n + M) = w_needle * n + w_needle * M := Nat.mul_add w_needle n M
  have h2 : M * (w_needle + n * w_bg) = M * w_needle + M * (n * w_bg) := Nat.mul_add M w_needle (n * w_bg)
  rw [h1, h2]
  have h_comm : w_needle * M = M * w_needle := Nat.mul_comm w_needle M
  have h_mul : w_needle * n ≤ (M * w_bg) * n := Nat.mul_le_mul_right n h_ratio
  have h_assoc : (M * w_bg) * n = M * (n * w_bg) := by
    rw [Nat.mul_assoc M w_bg n, Nat.mul_comm w_bg n]
  rw [h_assoc] at h_mul
  omega

end SubquadraticKernelAttn
