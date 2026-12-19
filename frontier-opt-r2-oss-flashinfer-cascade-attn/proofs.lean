/-
  Formal Proofs for FlashInfer Cascade Attention (Multi-Level Shared-Prefix LSE-Merging).

  Pure Lean 4 `Init` only — ZERO external imports, ZERO `sorry`, ZERO custom axioms.

  Algebraic representation of an attention state over a KV segment S:
    - `num = ∑_{i ∈ S} w_i · v_i`  (weighted value numerator, `Z · O`)
    - `denom = ∑_{i ∈ S} w_i`      (partition function `Z = exp(LSE)`)
  Merging two disjoint KV segments S₁ and S₂ gives `(O₁, Z₁) ⊕ (O₂, Z₂) = ((Z₁·O₁ + Z₂·O₂)/(Z₁+Z₂), Z₁+Z₂)`,
  which is exact addition on `(num, denom)` pairs with cross-multiplied normalized identity.
-/

namespace FlashInferCascadeAttn

/-- Exact algebraic attention state `(num, denom)` where normalized output is `O = num / denom`. -/
structure AttnState where
  num : Int
  denom : Nat
  deriving Repr, DecidableEq

/-- Empty attention segment state (corresponds to `LSE = -inf`, `Z = 0`, `O = 0`). -/
def emptyState : AttnState :=
  { num := 0, denom := 0 }

/-- Associative attention state merge operator `(O₁, Z₁) ⊕ (O₂, Z₂)`. -/
def mergeState (s1 s2 : AttnState) : AttnState :=
  { num := s1.num + s2.num, denom := s1.denom + s2.denom }

/-- Evaluate a KV segment represented as a list of `(weight, value)` pairs. -/
def evalSegment : List (Nat × Int) → AttnState
  | [] => emptyState
  | (w, v) :: rest =>
      let tail := evalSegment rest
      { num := Int.ofNat w * v + tail.num, denom := w + tail.denom }

/-- Theorem 1: Attention state merge `⊕` is strictly associative. -/
theorem merge_state_assoc (s1 s2 s3 : AttnState) :
    mergeState (mergeState s1 s2) s3 = mergeState s1 (mergeState s2 s3) := by
  cases s1; cases s2; cases s3
  simp only [mergeState]
  congr 1 <;> omega

/-- Theorem 2: Attention state merge `⊕` is commutative (KV segment order independence). -/
theorem merge_state_comm (s1 s2 : AttnState) :
    mergeState s1 s2 = mergeState s2 s1 := by
  cases s1; cases s2
  simp only [mergeState]
  congr 1 <;> omega

/-- Theorem 3: Empty state `(0, 0)` is a two-sided identity for `mergeState` (FlashInfer `-inf` guard). -/
theorem merge_state_empty_identity (s : AttnState) :
    mergeState s emptyState = s ∧ mergeState emptyState s = s := by
  cases s
  simp only [mergeState, emptyState]
  constructor <;> (congr 1 <;> omega)

/-- Theorem 4: Merging two KV segments equals unified attention over their concatenation `K₁ ++ K₂`. -/
theorem merge_equals_unified_concat (seg1 seg2 : List (Nat × Int)) :
    evalSegment (seg1 ++ seg2) = mergeState (evalSegment seg1) (evalSegment seg2) := by
  induction seg1 with
  | nil =>
      simp only [List.nil_append, evalSegment, mergeState, emptyState]
      cases evalSegment seg2
      simp only [Int.zero_add, Nat.zero_add]
  | cons head tail ih =>
      rcases head with ⟨w, v⟩
      simp only [List.cons_append, evalSegment, ih, mergeState]
      congr 1 <;> omega

/-- Theorem 5: Exact normalized weighted-average identity:
    if `s1.num = Z1 * O1` and `s2.num = Z2 * O2`, then the merged state numerator satisfies
    `(mergeState s1 s2).num = Z1 * O1 + Z2 * O2` and `(mergeState s1 s2).denom = Z1 + Z2`. -/
theorem normalized_weighted_average_identity
    (o1 o2 : Int) (z1 z2 : Nat) :
    let s1 : AttnState := { num := Int.ofNat z1 * o1, denom := z1 }
    let s2 : AttnState := { num := Int.ofNat z2 * o2, denom := z2 }
    (mergeState s1 s2).num = Int.ofNat z1 * o1 + Int.ofNat z2 * o2 ∧
    (mergeState s1 s2).denom = z1 + z2 := by
  simp [mergeState]

/-- Theorem 6: 3-level Cascade tree equivalence — merging `(sys ⊕ doc) ⊕ uniq` equals
    `sys ⊕ (doc ⊕ uniq)` and equals unified attention over `sys ++ doc ++ uniq`. -/
theorem three_level_cascade_unified
    (sys doc uniq : List (Nat × Int)) :
    mergeState (mergeState (evalSegment sys) (evalSegment doc)) (evalSegment uniq) =
    evalSegment (sys ++ doc ++ uniq) := by
  rw [← merge_equals_unified_concat sys doc]
  rw [← merge_equals_unified_concat (sys ++ doc) uniq]

/-- Theorem 7: Strict HBM KV read reduction for 2-level Cascade Attention:
    `L_shared + B * L_unique < B * (L_shared + L_unique)` whenever `B ≥ 2` and `L_shared > 0`. -/
theorem cascade_2level_strict_hbm_reduction
    (B L_shared L_unique : Nat)
    (hB : 2 ≤ B)
    (hL : 0 < L_shared) :
    L_shared + B * L_unique < B * (L_shared + L_unique) := by
  rw [Nat.mul_add]
  have hmul : 2 * L_shared ≤ B * L_shared := Nat.mul_le_mul_right L_shared hB
  omega

/-- Theorem 8: Exact KV token read savings formula for 2-level Cascade Attention:
    standard reads minus cascade reads equals `(B - 1) * L_shared` (an exact `B×` reduction on shared KV). -/
theorem cascade_2level_exact_savings
    (B L_shared L_unique : Nat)
    (hB : 1 ≤ B) :
    B * (L_shared + L_unique) - (L_shared + B * L_unique) = (B - 1) * L_shared := by
  rw [Nat.mul_add, Nat.sub_mul, Nat.one_mul]
  have hle : L_shared ≤ B * L_shared := by
    have h1 := Nat.mul_le_mul_right L_shared hB
    simpa using h1
  omega

/-- Theorem 9: 3-level Cascade Attention strictly reduces KV reads over 2-level Cascade
    whenever `G` document groups satisfy `G < B` and `L_doc > 0`. -/
theorem cascade_3level_beats_2level_shared_doc
    (B G L_sys L_doc L_unique : Nat)
    (hG : G < B)
    (hDoc : 0 < L_doc) :
    L_sys + G * L_doc + B * L_unique < L_sys + B * (L_doc + L_unique) := by
  rw [Nat.mul_add]
  have hlt : G * L_doc < B * L_doc := Nat.mul_lt_mul_of_pos_right hG hDoc
  omega

/-- Theorem 10: Boundary zero-savings theorem — at `B = 1` (or `L_shared = 0`),
    2-level Cascade saves zero KV reads (`L_shared + B * L_unique = B * (L_shared + L_unique)`),
    explaining why cascading at `B = 1` incurs pure merge kernel overhead. -/
theorem cascade_zero_savings_at_unit_batch_or_no_prefix
    (B L_shared L_unique : Nat)
    (h : B = 1 ∨ L_shared = 0) :
    L_shared + B * L_unique = B * (L_shared + L_unique) := by
  rcases h with rfl | rfl
  · simp
  · simp

end FlashInferCascadeAttn
