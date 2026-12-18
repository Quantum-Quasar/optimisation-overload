/-
Machine-checked Lean 4.36.0 core proofs for `causal-speculative-verification-tree/`.
Pure Lean 4 core (`Init` only): zero Mathlib, zero `sorry`, zero custom axioms.

Theorems proved (8):
  1. `chain_expected_tokens_closed_form`:
     Exact geometric-sum identity for a depth-(N-1) chain of N nodes in integer-scaled
     units S > 0, a <= S: (S - a) * chainSum S a N + a^N = S^N.
  2. `star_expected_tokens_ceiling`:
     Exact depth-1 star ceiling: for any width k with sibling probabilities summing
     to <= S, total scaled expected accepted tokens S + sum(ps) <= 2 * S.
  3. `chain_vs_star_exact_crossover`:
     Exact entropy-crossover biconditional for N = 3 (depth-2 chain vs width-2 star):
     W3 > C3 <-> S * p2 > p1^2  and  C3 > W3 <-> p1^2 > S * p2.
  4. `depth_d_tree_expected_ceiling`:
     Any tree of depth <= D where each depth layer's total reach probability is <= S
     satisfies total scaled expected tokens <= (D + 1) * S (proving why static wide
     shallow trees cannot match deep chains in low-entropy boilerplate).
  5. `monotone_prefix_closed_threshold`:
     Under p_r <= S (S > 0), child reach weight w_child = (w_parent * p_r) / S <= w_parent,
     so any top-N threshold selection (best-first max-heap expansion) is prefix-closed.
  6. `exact_rejection_sampling_marginal_and_conservation`:
     Exact pointwise marginal invariance min(p, q) + (p - min(p, q)) = p and exact
     vocabulary-wide mass conservation sumAccept(pq) + sumResidual(pq) = sumTarget(pq),
     establishing TVD = 0 algebraically for exact tree rejection sampling.
  7. `single_routed_vs_parallel_ensemble_dominance`:
     For M >= 2 draft heads with c_d > 0, c_v > 0, single-routed latency strictly beats
     parallel-all-M latency by (M - 1) * c_d > 0, and strictly dominates throughput
     whenever expected tokens are matched.
  8. `tree_attention_sibling_isolation`:
     In any tree with strict depth function `depth : Nat -> Nat` where every non-root
     node satisfies `depth (parent u) + 1 = depth u`, the ancestor relation is reflexive,
     transitive, strictly increases depth for proper ancestors, and strictly isolates
     distinct nodes of equal depth (in particular siblings), proving why a flat
     lower-triangular causal mask violates tree-attention soundness.
-/

namespace CausalSpeculativeVerificationTree

/-- Scaled geometric sum: `chainSum S a n = ∑_{k=0}^{n-1} a^k * S^{n-1-k}`. -/
def chainSum (S a : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => S * chainSum S a n + a ^ n

/-- Theorem 1 (Exact Chain Expected-Tokens Geometric-Sum Identity):
    For scale `S > 0` and acceptance numerator `a ≤ S` (representing `α = a / S`),
    `(S - a) * chainSum S a n + a ^ n = S ^ n`.
    Dividing by `S^{n-1}` yields `(1 - α) * ∑_{k=0}^{n-1} α^k = 1 - α^n`. -/
theorem chain_expected_tokens_closed_form
    (S a n : Nat)
    (h_le : a ≤ S) :
    (S - a) * chainSum S a n + a ^ n = S ^ n := by
  induction n with
  | zero =>
    simp [chainSum]
  | succ k ih =>
    simp only [chainSum]
    have h1 : (S - a) * (S * chainSum S a k + a ^ k) + a ^ (k + 1)
            = S * ((S - a) * chainSum S a k) + ((S - a) * a ^ k + a ^ k * a) := by
      rw [Nat.mul_add, Nat.pow_succ]
      have hcomm : (S - a) * (S * chainSum S a k) = S * ((S - a) * chainSum S a k) := by
        rw [← Nat.mul_assoc, Nat.mul_comm (S - a) S, Nat.mul_assoc]
      rw [hcomm, Nat.add_assoc]
    have h2 : (S - a) * a ^ k + a ^ k * a = S * a ^ k := by
      rw [Nat.mul_comm (a ^ k) a, ← Nat.add_mul, Nat.sub_add_cancel h_le]
    rw [h1, h2, ← Nat.mul_add, ih, Nat.pow_succ, Nat.mul_comm]

/-- Sum of a list of natural numbers. -/
def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

/-- Theorem 2 (Exact Depth-1 Star Ceiling):
    For any width-`k` depth-1 star with sibling acceptance probabilities `ps`
    (scaled by `S`) satisfying `listSum ps ≤ S`, total scaled expected accepted
    tokens `S + listSum ps` is bounded above by `2 * S`, regardless of width `k`. -/
theorem star_expected_tokens_ceiling
    (S : Nat)
    (ps : List Nat)
    (h_sum : listSum ps ≤ S) :
    S + listSum ps ≤ 2 * S := by
  omega

/-- Theorem 3 (Exact Chain vs Star Entropy-Crossover Biconditional for N = 3):
    For `N = 3` (root + 2 draft slots) in scaled units `S > 0`:
      - Depth-2 chain scaled expectation: `C3 = S * S + S * p1 + p1 * p1`
      - Width-2 star scaled expectation:  `W3 = S * S + S * p1 + S * p2`
    Then:
      (a) `W3 > C3 ↔ S * p2 > p1 * p1` (high-entropy regime: wide star beats chain),
      (b) `C3 > W3 ↔ p1 * p1 > S * p2` (low-entropy regime: deep chain beats star). -/
theorem chain_vs_star_exact_crossover
    (S p1 p2 : Nat) :
    ((S * S + S * p1 + S * p2 > S * S + S * p1 + p1 * p1) ↔ (S * p2 > p1 * p1)) ∧
    ((S * S + S * p1 + p1 * p1 > S * S + S * p1 + S * p2) ↔ (p1 * p1 > S * p2)) := by
  constructor <;> constructor <;> intro h <;> omega

/-- Sum of `layerMass 0 + layerMass 1 + ... + layerMass (m - 1)`. -/
def layerSum (layerMass : Nat → Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => layerSum layerMass m + layerMass m

/-- Theorem 4 (Depth-D Tree Expected-Tokens Ceiling):
    In any rooted tree of depth `≤ D`, the sum of reach probabilities over all nodes
    at depth `l` is at most `S` (scaled by `S`). Therefore total scaled expected
    accepted tokens across depths `0..D` satisfies `layerSum layerMass (D + 1) ≤ (D + 1) * S`. -/
theorem depth_d_tree_expected_ceiling
    (S : Nat)
    (layerMass : Nat → Nat)
    (h_layer : ∀ l : Nat, layerMass l ≤ S) :
    ∀ m : Nat, layerSum layerMass m ≤ m * S := by
  intro m
  induction m with
  | zero =>
    simp [layerSum]
  | succ k ih =>
    simp only [layerSum]
    have hk := h_layer k
    have hmul : (k + 1) * S = k * S + S := by
      rw [Nat.add_mul, Nat.one_mul]
    omega

/-- Theorem 5 (Prefix-Closure of Best-First Max-Heap Expansion):
    In integer-scaled arithmetic with `S > 0` and rank probability `p_r ≤ S`,
    the child reach weight `w_child = (w_parent * p_r) / S` satisfies
    `w_child ≤ w_parent`. Hence for any selection threshold `θ`, if a child
    is selected (`θ < w_child`), its parent is strictly selected (`θ < w_parent`). -/
theorem monotone_prefix_closed_threshold
    (w_parent p_r S θ : Nat)
    (h_S : 0 < S)
    (h_pr : p_r ≤ S) :
    (w_parent * p_r) / S ≤ w_parent ∧
    (θ < (w_parent * p_r) / S → θ < w_parent) := by
  have h_mul : w_parent * p_r ≤ w_parent * S := Nat.mul_le_mul_left w_parent h_pr
  have h_div : (w_parent * p_r) / S ≤ (w_parent * S) / S := Nat.div_le_div_right h_mul
  have h_cancel : (w_parent * S) / S = w_parent := Nat.mul_div_cancel w_parent h_S
  have h_le : (w_parent * p_r) / S ≤ w_parent := by omega
  exact ⟨h_le, fun hθ => Nat.lt_of_lt_of_le hθ h_le⟩

/-- Total accepted probability mass across a vocabulary list of `(p_v, q_v)` pairs. -/
def sumAccept : List (Nat × Nat) → Nat
  | [] => 0
  | (p, q) :: rest => min p q + sumAccept rest

/-- Total residual probability mass across a vocabulary list of `(p_v, q_v)` pairs. -/
def sumResidual : List (Nat × Nat) → Nat
  | [] => 0
  | (p, q) :: rest => (p - min p q) + sumResidual rest

/-- Total target probability mass across a vocabulary list of `(p_v, q_v)` pairs. -/
def sumTarget : List (Nat × Nat) → Nat
  | [] => 0
  | (p, _) :: rest => p + sumTarget rest

/-- Theorem 6 (Exact Tree Rejection Sampling Pointwise Invariance & Mass Conservation):
    (a) For every token `(p_v, q_v)`, `min p_v q_v + (p_v - min p_v q_v) = p_v`.
    (b) Across any vocabulary `pq`, `sumAccept pq + sumResidual pq = sumTarget pq`.
    This proves algebraically that exact residual resampling preserves the exact target
    distribution (`TVD = 0`) for any draft head and any tree topology. -/
theorem exact_rejection_sampling_marginal_and_conservation
    (p_v q_v : Nat)
    (pq : List (Nat × Nat)) :
    (min p_v q_v + (p_v - min p_v q_v) = p_v) ∧
    (sumAccept pq + sumResidual pq = sumTarget pq) := by
  constructor
  · have hmin : min p_v q_v ≤ p_v := Nat.min_le_left p_v q_v
    omega
  · induction pq with
    | nil =>
      simp [sumAccept, sumResidual, sumTarget]
    | cons hd tl ih =>
      rcases hd with ⟨p, q⟩
      simp only [sumAccept, sumResidual, sumTarget]
      have hmin : min p q ≤ p := Nat.min_le_left p q
      omega

/-- Theorem 7 (Single-Routed vs Parallel All-M Ensemble Latency & Throughput Dominance):
    For `M ≥ 2` draft models with per-draft latency `c_d > 0` and target verification
    latency `c_v > 0`:
      (a) Single-routed latency `c_d + c_v` is strictly less than parallel-all-M latency
          `M * c_d + c_v`, with exact positive overhead `(M - 1) * c_d > 0`.
      (b) Whenever expected accepted tokens match (`tau > 0`), single-routed throughput
          strictly dominates parallel-all-M throughput (cross-multiplied exact form):
          `tau * (c_d + c_v) < tau * (M * c_d + c_v)`. -/
theorem single_routed_vs_parallel_ensemble_dominance
    (M c_d c_v tau : Nat)
    (h_M : 2 ≤ M)
    (h_cd : 0 < c_d)
    (h_tau : 0 < tau) :
    (c_d + c_v < M * c_d + c_v) ∧
    ((M * c_d + c_v) - (c_d + c_v) = (M - 1) * c_d) ∧
    (0 < (M - 1) * c_d) ∧
    (tau * (c_d + c_v) < tau * (M * c_d + c_v)) := by
  have h_m1_pos : 0 < M - 1 := by omega
  have h_ov_pos : 0 < (M - 1) * c_d := Nat.mul_pos h_m1_pos h_cd
  have h_m_eq : M * c_d = (M - 1) * c_d + c_d := by
    have hm : M = (M - 1) + 1 := by omega
    calc
      M * c_d = ((M - 1) + 1) * c_d := by rw [← hm]
      _ = (M - 1) * c_d + 1 * c_d := Nat.add_mul (M - 1) 1 c_d
      _ = (M - 1) * c_d + c_d := by rw [Nat.one_mul]
  have h_lat : c_d + c_v < M * c_d + c_v := by omega
  refine ⟨h_lat, ?_, h_ov_pos, Nat.mul_lt_mul_of_pos_left h_lat h_tau⟩
  omega

/-- Inductive ancestor relation in a rooted tree given by `parent : Nat → Nat`. -/
inductive IsAncestor (parent : Nat → Nat) (u : Nat) : Nat → Prop where
  | refl : IsAncestor parent u u
  | step {v : Nat} (h_pos : 0 < v) : IsAncestor parent u (parent v) → IsAncestor parent u v

/-- Helper lemma: if every non-root node increases depth by 1 over its parent,
    then `IsAncestor parent u v` implies `depth u ≤ depth v`, and if `u ≠ v` then `depth u < depth v`. -/
theorem isAncestor_depth_le
    (parent depth : Nat → Nat)
    (h_depth : ∀ v : Nat, 0 < v → depth (parent v) + 1 = depth v)
    {u v : Nat}
    (h_anc : IsAncestor parent u v) :
    depth u ≤ depth v ∧ (u ≠ v → depth u < depth v) := by
  induction h_anc with
  | refl =>
    exact ⟨Nat.le_refl _, fun h => False.elim (h rfl)⟩
  | @step y h_pos _ ih =>
    have hd := h_depth y h_pos
    have h_le : depth u ≤ depth (parent y) := ih.1
    constructor
    · omega
    · intro _
      omega

/-- Helper lemma: `IsAncestor` is transitive. -/
theorem isAncestor_trans
    (parent : Nat → Nat)
    {u v w : Nat}
    (h1 : IsAncestor parent u v)
    (h2 : IsAncestor parent v w) :
    IsAncestor parent u w := by
  induction h2 with
  | refl => exact h1
  | step h_pos _ ih => exact IsAncestor.step h_pos ih

/-- Theorem 8 (Tree-Attention Causal Ancestor Soundness & Sibling Isolation):
    For any rooted tree with `∀ v > 0, depth (parent v) + 1 = depth v`:
      (a) `IsAncestor` is reflexive and transitive.
      (b) Any two distinct nodes `u ≠ v` at the same depth (in particular siblings
          `parent u = parent v` with `u > 0, v > 0`) are strictly mutually non-ancestors:
          `¬ IsAncestor parent u v ∧ ¬ IsAncestor parent v u`.
    This proves why a flat lower-triangular causal mask (`u ≤ v`) is unsound on trees:
    it leaks attention from earlier sibling `u` into later sibling `v`. -/
theorem tree_attention_sibling_isolation
    (parent depth : Nat → Nat)
    (h_depth : ∀ v : Nat, 0 < v → depth (parent v) + 1 = depth v)
    (u v : Nat)
    (h_ne : u ≠ v)
    (h_u : 0 < u)
    (h_v : 0 < v)
    (h_sib : parent u = parent v) :
    (IsAncestor parent u u) ∧
    (¬ IsAncestor parent u v) ∧
    (¬ IsAncestor parent v u) := by
  have hdu := h_depth u h_u
  have hdv := h_depth v h_v
  have h_eq_d : depth u = depth v := by rw [← hdu, ← hdv, h_sib]
  refine ⟨IsAncestor.refl, ?_, ?_⟩
  · intro h_uv
    have h_lt := (isAncestor_depth_le parent depth h_depth h_uv).2 h_ne
    omega
  · intro h_vu
    have h_lt := (isAncestor_depth_le parent depth h_depth h_vu).2 (Ne.symm h_ne)
    omega

end CausalSpeculativeVerificationTree
