/-
  Machine-Checked Lean 4 Proofs for SwiGLU Gate-First Early-Exit
  and Output-Sparsity Column/Row Pruning.

  Pure Lean 4 core (`Init` only — ZERO Mathlib, ZERO sorry, ZERO custom axioms).
-/

namespace SwiGLUSkip

/-! ### 1. Exact Algebraic Equivalence for Zero-Gate Skipping (`tau = 0` / ReGLU) -/

/-- Theorem 1: A zero gate value annihilates both the `W_u` column and `W_down` row contribution. -/
theorem zero_gate_annihilates_neuron (u w_down : Int) :
    (0 : Int) * u * w_down = 0 := by
  simp

/-- Exact FFN scalar output sum over neurons `(a_j, u_j, w_down_j)`. -/
def ffnSum : List (Int × Int × Int) → Int
  | [] => 0
  | (a, u, w) :: rest => a * u * w + ffnSum rest

/-- Gate-first early-exit filter: skip every neuron with `a_j = 0`. -/
def skipZeroGate : List (Int × Int × Int) → List (Int × Int × Int)
  | [] => []
  | (a, u, w) :: rest =>
    if a == 0 then skipZeroGate rest else (a, u, w) :: skipZeroGate rest

/-- Theorem 2: Exact zero-gate skipping preserves the FFN output sum identically
    for arbitrary neuron lists of any length. -/
theorem exact_zero_skip_preserves_ffn_sum (neurons : List (Int × Int × Int)) :
    ffnSum (skipZeroGate neurons) = ffnSum neurons := by
  induction neurons with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨a, u, w⟩
    by_cases h : a == 0
    · have ha : a = 0 := by
        simpa [beq_iff_eq] using h
      simp [skipZeroGate, ha, ffnSum, ih]
    · simp [skipZeroGate, h, ffnSum, ih]

/-- Theorem 3: Accumulator invariance when dropping a zero-gated neuron in streaming FFN accumulation. -/
theorem zero_gate_accumulator_invariance (acc u w_down : Int) :
    acc + (0 : Int) * u * w_down = acc := by
  simp

/-! ### 2. Bounded-Error Pruning Guarantees (`|a_j| ≤ tau`) -/

/-- Theorem 4: Single pruned neuron error bound (`a ≤ tau → a * u * w ≤ tau * u * w`). -/
theorem single_pruned_neuron_error_bound (a tau u w : Nat) (h : a ≤ tau) :
    a * u * w ≤ tau * u * w := by
  have h1 : a * u ≤ tau * u := Nat.mul_le_mul_right u h
  exact Nat.mul_le_mul_right w h1

/-- Total absolute error sum over skipped neurons `(a_j, u_j, w_j)` in Nat magnitudes. -/
def skippedErrorSum : List (Nat × Nat × Nat) → Nat
  | [] => 0
  | (a, u, w) :: rest => a * u * w + skippedErrorSum rest

/-- Total L1 norm of skipped `u_j` activations. -/
def skippedUSum : List (Nat × Nat × Nat) → Nat
  | [] => 0
  | (_, u, _) :: rest => u + skippedUSum rest

/-- Predicate: every skipped neuron satisfies `a_j ≤ tau` and `w_j ≤ W_max`. -/
def allBounded (tau W_max : Nat) : List (Nat × Nat × Nat) → Prop
  | [] => True
  | (a, _, w) :: rest => a ≤ tau ∧ w ≤ W_max ∧ allBounded tau W_max rest

/-- Theorem 5: Aggregate output error bound over arbitrarily many pruned neurons:
    `∑ |a_j| * |u_j| * |w_j| ≤ tau * (∑ |u_j|) * W_max`. -/
theorem aggregate_pruned_error_bound
    (tau W_max : Nat)
    (skipped : List (Nat × Nat × Nat))
    (hb : allBounded tau W_max skipped) :
    skippedErrorSum skipped ≤ tau * skippedUSum skipped * W_max := by
  induction skipped with
  | nil => simp [skippedErrorSum, skippedUSum]
  | cons hd tl ih =>
    rcases hd with ⟨a, u, w⟩
    rcases hb with ⟨ha, hw, htl⟩
    have ih' := ih htl
    have h_head1 : a * u ≤ tau * u := Nat.mul_le_mul_right u ha
    have h_head2 : a * u * w ≤ tau * u * W_max := Nat.mul_le_mul h_head1 hw
    have h_sum : a * u * w + skippedErrorSum tl ≤ tau * u * W_max + tau * skippedUSum tl * W_max :=
      Nat.add_le_add h_head2 ih'
    have h_rhs : tau * u * W_max + tau * skippedUSum tl * W_max =
        tau * (u + skippedUSum tl) * W_max := by
      rw [Nat.mul_add, Nat.add_mul]
    simpa [skippedErrorSum, skippedUSum, h_rhs] using h_sum

/-- Theorem 6: Squared L2 output error bound (`err ≤ tau * U * W → err^2 ≤ (tau * U * W)^2`). -/
theorem l2_squared_error_bound (err tau U W : Nat) (h : err ≤ tau * U * W) :
    err * err ≤ (tau * U * W) * (tau * U * W) :=
  Nat.mul_le_mul h h

/-! ### 3. SwiGLU Gate-First FLOP Reduction Formula `(1 + 2(1 - s)) / 3` -/

/-- Dense SwiGLU MACs: `W_g (d*d_ff) + W_u (d*d_ff) + W_down (d*d_ff) = 3 * d * d_ff`. -/
def denseSwiGLUMacs (d d_ff : Nat) : Nat :=
  3 * d * d_ff

/-- Gate-first sparse SwiGLU MACs: full `W_g (d*d_ff)` + column-pruned `W_u (d*k)` + row-pruned `W_down (d*k)`. -/
def gateFirstMacs (d d_ff k_active : Nat) : Nat :=
  d * d_ff + 2 * d * k_active

/-- Theorem 7: Exact factorization of gate-first MACs as `d * (d_ff + 2 * k_active)`. -/
theorem gate_first_macs_factorization (d d_ff k_active : Nat) :
    gateFirstMacs d d_ff k_active = d * (d_ff + 2 * k_active) := by
  unfold gateFirstMacs
  rw [Nat.mul_add]
  have h : 2 * d * k_active = d * (2 * k_active) := by
    rw [Nat.mul_comm 2 d, Nat.mul_assoc]
  rw [h]

/-- Theorem 8: Exact sparsity-fraction FLOP identity (`(1 + 2(1 - s)) / 3 = 1 - 2s/3`).
    With `d_ff = k_active + k_skip`, `gateFirstMacs + 2 * d * k_skip = denseSwiGLUMacs`. -/
theorem swiglu_flop_savings_identity (d k_active k_skip : Nat) :
    gateFirstMacs d (k_active + k_skip) k_active + 2 * d * k_skip =
      denseSwiGLUMacs d (k_active + k_skip) := by
  unfold gateFirstMacs denseSwiGLUMacs
  have h1 : 3 * d * (k_active + k_skip) = d * (k_active + k_skip) + 2 * d * (k_active + k_skip) := by
    rw [← Nat.add_mul]
    have h3 : d + 2 * d = 3 * d := by omega
    rw [h3]
  rw [h1, Nat.mul_add (2 * d), Nat.add_assoc]

/-- Theorem 9: Strict FLOP reduction whenever at least one neuron is skipped (`k_skip > 0`, `d > 0`). -/
theorem swiglu_strict_flop_reduction (d k_active k_skip : Nat) (hd : 0 < d) (hs : 0 < k_skip) :
    gateFirstMacs d (k_active + k_skip) k_active < denseSwiGLUMacs d (k_active + k_skip) := by
  rw [← swiglu_flop_savings_identity d k_active k_skip]
  have hpos : 0 < 2 * d * k_skip := Nat.mul_pos (Nat.mul_pos (by decide) hd) hs
  exact Nat.lt_add_of_pos_right hpos

/-- Theorem 10: Asymptotic `2/3` maximum FLOP savings floor at 100% sparsity (`k_active = 0`).
    Gate projection `W_g` alone costs exactly `1/3` of dense SwiGLU (`3 * gateFirst(0) = dense`). -/
theorem swiglu_two_thirds_asymptotic_floor (d d_ff : Nat) :
    3 * gateFirstMacs d d_ff 0 = denseSwiGLUMacs d d_ff := by
  unfold gateFirstMacs denseSwiGLUMacs
  simp [Nat.mul_assoc]

/-- Theorem 11: Exact `50%` sparsity (`d_ff = 2 * k`, `k_active = k`) cuts total FFN FLOPs by `1/3`
    (`3 * gateFirst = 2 * dense`, i.e., `1.5x` FLOP reduction). -/
theorem swiglu_half_sparsity_exact_ratio (d k : Nat) :
    3 * gateFirstMacs d (2 * k) k = 2 * denseSwiGLUMacs d (2 * k) := by
  unfold gateFirstMacs denseSwiGLUMacs
  have h1 : d * (2 * k) + 2 * d * k = 4 * (d * k) := by
    have ha : d * (2 * k) = 2 * (d * k) := by rw [Nat.mul_left_comm]
    have hb : 2 * d * k = 2 * (d * k) := by rw [Nat.mul_assoc]
    rw [ha, hb]
    omega
  have h2 : 3 * d * (2 * k) = 6 * (d * k) := by
    rw [Nat.mul_assoc, Nat.mul_left_comm d 2 k, ← Nat.mul_assoc]
  rw [h1, h2]
  omega

end SwiGLUSkip
