/-
  Formal Lean 4.36.0 core (Init-only) proofs for:
  `highres-anyres-vit-tile-packing` — Sequence-packed variable-resolution (AnyRes)
  ViT dynamic tile batching and quadratic-cost-aware DP load balancing.
  Zero Mathlib, zero `sorry`, zero custom axioms.
-/

namespace AnyResTilePacking

/-- Theorem 1: Rectangular pad-to-max allocates at least as many tokens as ragged packing. -/
theorem padded_tokens_ge_packed :
    ∀ (xs : List Nat) (lmax : Nat),
      (∀ x ∈ xs, x ≤ lmax) →
      xs.sum ≤ xs.length * lmax := by
  intro xs lmax h
  induction xs with
  | nil => simp
  | cons a t ih =>
    have ha : a ≤ lmax := h a (by simp)
    have ht : t.sum ≤ t.length * lmax := ih (fun x hx => h x (by simp [hx]))
    simp only [List.sum_cons, List.length_cons]
    have hmul : (t.length + 1) * lmax = t.length * lmax + lmax := Nat.succ_mul t.length lmax
    omega

/-- Helper: sum of squares of a list of Nat. -/
def sumSq : List Nat → Nat
  | [] => 0
  | x :: xs => x * x + sumSq xs

/-- Theorem 2: Rectangular pad-to-max allocates at least as much quadratic attention work. -/
theorem padded_quad_ge_packed :
    ∀ (xs : List Nat) (lmax : Nat),
      (∀ x ∈ xs, x ≤ lmax) →
      sumSq xs ≤ xs.length * (lmax * lmax) := by
  intro xs lmax h
  induction xs with
  | nil => simp [sumSq]
  | cons a t ih =>
    have ha : a ≤ lmax := h a (by simp)
    have ha2 : a * a ≤ lmax * lmax := Nat.mul_le_mul ha ha
    have ht : sumSq t ≤ t.length * (lmax * lmax) := ih (fun x hx => h x (by simp [hx]))
    simp only [sumSq, List.length_cons]
    have hmul : (t.length + 1) * (lmax * lmax) = t.length * (lmax * lmax) + lmax * lmax :=
      Nat.succ_mul t.length (lmax * lmax)
    omega

/-- Theorem 3: Exact block-diagonal varlen attention strictly saves 2*a*b cross-sample ops. -/
theorem varlen_block_diag_savings (a b : Nat) (ha : 0 < a) (hb : 0 < b) :
    a * a + b * b + 2 * (a * b) = (a + b) * (a + b) ∧ a * a + b * b < (a + b) * (a + b) := by
  have h1 : a * a + b * b + 2 * (a * b) = (a + b) * (a + b) := by
    have e1 : (a + b) * (a + b) = a * a + a * b + (b * a + b * b) := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
    have e2 : b * a = a * b := Nat.mul_comm b a
    omega
  have hab : 0 < a * b := Nat.mul_pos ha hb
  exact ⟨h1, by omega⟩

/-- Theorem 4: Cumulative offsets `cu_seqlens` define strictly disjoint consecutive intervals. -/
theorem cu_seqlens_disjoint (c0 l1 l2 x y : Nat)
    (hx : c0 ≤ x ∧ x < c0 + l1)
    (hy : c0 + l1 ≤ y ∧ y < c0 + l1 + l2) :
    x ≠ y := by
  omega

/-- Theorem 5: Equal linear token sums (4k = k+k+k+k) cause 4x quadratic attention imbalance. -/
theorem equal_tokens_quad_imbalance (k : Nat) (hk : 0 < k) :
    (4 * k) * (4 * k) = 4 * (k * k + k * k + k * k + k * k) ∧
    k * k + k * k + k * k + k * k < (4 * k) * (4 * k) := by
  have hk2 : 0 < k * k := Nat.mul_pos hk hk
  have eq1 : (4 * k) * (4 * k) = 16 * (k * k) := by
    calc (4 * k) * (4 * k) = 4 * (k * (4 * k)) := Nat.mul_assoc 4 k (4 * k)
    _ = 4 * ((4 * k) * k) := by rw [Nat.mul_comm k (4 * k)]
    _ = 4 * (4 * (k * k)) := by rw [Nat.mul_assoc 4 k k]
    _ = (4 * 4) * (k * k) := (Nat.mul_assoc 4 4 (k * k)).symm
    _ = 16 * (k * k) := rfl
  omega

/-- Theorem 6: Power-of-2 bucket quantization incurs >3x quadratic blowup just above half-bucket (h ≥ 7). -/
theorem power2_bucket_quad_blowup (h : Nat) (hh : 7 ≤ h) :
    3 * ((h + 1) * (h + 1)) < (2 * h) * (2 * h) := by
  have e1 : (h + 1) * (h + 1) = h * h + 2 * h + 1 := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
    omega
  have e2 : (2 * h) * (2 * h) = 4 * (h * h) := by
    calc (2 * h) * (2 * h) = 2 * (h * (2 * h)) := Nat.mul_assoc 2 h (2 * h)
    _ = 2 * ((2 * h) * h) := by rw [Nat.mul_comm h (2 * h)]
    _ = 2 * (2 * (h * h)) := by rw [Nat.mul_assoc 2 h h]
    _ = (2 * 2) * (h * h) := (Nat.mul_assoc 2 2 (h * h)).symm
    _ = 4 * (h * h) := rfl
  have hsq : 7 * h ≤ h * h := Nat.mul_le_mul_right h hh
  omega

/-- Theorem 7: BFD bin placement preserves capacity invariant `load + seq_len ≤ cap`. -/
theorem bfd_capacity_preserved (load len cap : Nat) (hfit : load + len ≤ cap) :
    load + len ≤ cap ∧ load ≤ cap := by
  omega

/-- Theorem 8: Multi-GPU DP makespan lower bound: `P * max_load ≥ total_work`. -/
theorem dp_makespan_lower_bound :
    ∀ (loads : List Nat) (m : Nat),
      (∀ x ∈ loads, x ≤ m) →
      loads.sum ≤ loads.length * m := by
  intro loads m h
  exact padded_tokens_ge_packed loads m h

/-- Theorem 9: Exact token conservation across disjoint ragged bins. -/
theorem ragged_bin_token_conservation (b1 b2 : List Nat) :
    (b1 ++ b2).sum = b1.sum + b2.sum := by
  exact List.sum_append

end AnyResTilePacking
