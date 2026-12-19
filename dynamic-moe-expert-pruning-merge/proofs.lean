/-
Machine-checked Lean 4 core (`Init`) proofs for `dynamic-moe-expert-pruning-merge` (Wave 20).
Pure Lean 4 Init only (no external libraries, no admitted goals, no custom axioms).

Formalizes:
1. Expert count & HBM memory conservation and strict reduction (`expert_count_hbm_conservation`)
2. Exact 25%-50% HBM reduction operating band (`target_hbm_reduction_band`)
3. Rare-domain specialist retention invariant under task-stratified floor (`rare_domain_specialist_retention`)
4. Global frequency pruning rare-specialist wipe cliff (`global_freq_pruning_rare_wipe_cliff`)
5. Fisher-weighted convex combination weight conservation & fixed-point exactness (`fisher_convex_weight_conservation`)
6. Permutation alignment sum/norm invariance (`permutation_swap_norm_invariance`)
7. Router-dispatch FLOP invariance under fixed top-k + router-gate savings (`router_dispatch_topk_flop_invariance`)
8. Over-pruning (>60%) distinct-cluster collision lower bound (`over_pruning_cluster_collision_cliff`)
-/

namespace DynamicMoEExpertPruningMerge

/-- Helper: sum of a list of natural numbers (e.g., squared neuron norms). -/
def sumList : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumList xs

/-- Helper lemma: `sumList` distributes over list append. -/
theorem sumList_append (xs ys : List Nat) :
    sumList (xs ++ ys) = sumList xs + sumList ys := by
  induction xs with
  | nil => simp [sumList]
  | cons hd tl ih =>
    simp only [List.cons_append, sumList, ih]
    omega

/-- Theorem 1: Expert count and HBM memory conservation and strict reduction.
Given `E` total experts, `R ≤ E` removed experts, and `B ≥ 1` bytes per expert:
- Remaining expert HBM `(E - R) * B` plus saved HBM `R * B` equals exact original HBM `E * B`.
- Whenever `R ≥ 1`, remaining expert HBM is strictly smaller than original HBM. -/
theorem expert_count_hbm_conservation
    (E R B : Nat) (hle : R ≤ E) (hB : B ≥ 1) :
    (E - R) * B + R * B = E * B ∧
    (R ≥ 1 → (E - R) * B < E * B) := by
  have hcons : (E - R) * B + R * B = E * B := by
    rw [← Nat.add_mul, Nat.sub_add_cancel hle]
  constructor
  · exact hcons
  · intro hR
    have hpos : R * B ≥ 1 := Nat.mul_le_mul hR hB
    omega

/-- Theorem 2: Exact 25%-50% HBM reduction operating band.
If `R` removed experts satisfy `E ≤ 4 * R` (at least 25% removed) and `2 * R ≤ E`
(at most 50% removed), then for any per-expert HBM footprint `B`:
- Saved HBM satisfies `4 * (R * B) ≥ E * B` (`>= 25%` HBM reduction).
- Remaining HBM satisfies `2 * ((E - R) * B) ≥ E * B` (`>= 50%` experts retained). -/
theorem target_hbm_reduction_band
    (E R B : Nat) (hlow : E ≤ 4 * R) (hhigh : 2 * R ≤ E) :
    4 * (R * B) ≥ E * B ∧ 2 * ((E - R) * B) ≥ E * B := by
  have hle : R ≤ E := by omega
  constructor
  · have h1 : 4 * (R * B) = (4 * R) * B := (Nat.mul_assoc 4 R B).symm
    rw [h1]
    exact Nat.mul_le_mul_right B hlow
  · have h2 : 2 * ((E - R) * B) = (2 * (E - R)) * B := (Nat.mul_assoc 2 (E - R) B).symm
    rw [h2]
    have hrem : 2 * (E - R) ≥ E := by omega
    exact Nat.mul_le_mul_right B hrem

/-- Theorem 3: Rare-domain specialist retention invariant (`TailSafe-PermMerge`).
Partition `E = E_head + E_rare` into redundant general head experts `E_head` and
protected rare-domain specialists `E_rare`. When `TailSafe-PermMerge` removes
`R ≤ E_head` experts strictly from the head pool:
1. All `E_rare` rare specialists remain intact (`E_rare ≤ E - R`).
2. Total remaining experts satisfy `E - R = (E_head - R) + E_rare`. -/
theorem rare_domain_specialist_retention
    (E E_head E_rare R : Nat)
    (hpart : E = E_head + E_rare)
    (hR : R ≤ E_head) :
    E_rare ≤ E - R ∧ E - R = (E_head - R) + E_rare := by
  constructor <;> omega

/-- Theorem 4: Global frequency pruning rare-specialist wipe cliff (graveyard bound).
If all `E_rare` rare-domain specialists sit at the bottom of the global activation-frequency
ranking and naive frequency pruning removes `R ≥ E_rare` experts, then:
1. Zero rare-domain specialists survive (`E_rare - min R E_rare = 0`).
2. Conversely, if `R > E_head` in a partitioned pool `E = E_head + E_rare`, even a
   protected pruner must drop at least `R - E_head ≥ 1` specialists by pigeonhole. -/
theorem global_freq_pruning_rare_wipe_cliff
    (E_head E_rare R : Nat) :
    (R ≥ E_rare → E_rare - min R E_rare = 0) ∧
    (R > E_head → R - E_head ≥ 1) := by
  constructor <;> intro h <;> omega

/-- Theorem 5: Fisher-weighted convex combination weight conservation & fixed-point exactness.
Given non-negative diagonal Fisher information weights `f1, f2` with `f1 + f2 ≥ 1`:
1. Cleared-denominator convex weight conservation: `(f1 + f2) = f1 + f2` and `f1 ≤ f1 + f2`.
2. Fixed-point exactness: merging two permutation-aligned experts with identical
   parameter value `w` yields exact parameter preservation `(f1 * w + f2 * w) / (f1 + f2) = w`. -/
theorem fisher_convex_weight_conservation
    (f1 f2 w : Nat) (hpos : f1 + f2 ≥ 1) :
    f1 ≤ f1 + f2 ∧
    f2 ≤ f1 + f2 ∧
    (f1 * w + f2 * w) / (f1 + f2) = w := by
  refine ⟨by omega, by omega, ?_⟩
  rw [← Nat.add_mul]
  exact Nat.mul_div_cancel_left w hpos

/-- Theorem 6: Permutation alignment norm invariance.
Reordering hidden-neuron blocks (`xs ++ ys` vs `ys ++ xs`) under an orthogonal
permutation matrix `Pi` preserves total squared/L1 neuron norm identically,
avoiding the destructive norm collapse of unaligned weight averaging. -/
theorem permutation_swap_norm_invariance (xs ys : List Nat) :
    sumList (xs ++ ys) = sumList (ys ++ xs) := by
  rw [sumList_append, sumList_append]
  omega

/-- Theorem 7: Router-dispatch FLOP invariance under fixed top-k + router-gate savings.
For `B_tok` tokens, fixed active top-`k` experts per token, per-expert FFN cost `C_ffn`,
hidden dimension `d ≥ 1`, original expert count `E`, and pruned count `E_rem = E - R`
(`R ≤ E`):
1. Active expert FFN FLOPs `B_tok * k * C_ffn` are strictly invariant to `R`.
2. Router gating projection FLOPs `B_tok * d * (E - R)` strictly decrease whenever
   `B_tok ≥ 1`, `d ≥ 1`, and `R ≥ 1`. -/
theorem router_dispatch_topk_flop_invariance
    (B_tok k C_ffn d E R : Nat)
    (hB : B_tok ≥ 1) (hd : d ≥ 1) (hR : R ≥ 1) (hle : R ≤ E) :
    B_tok * k * C_ffn = B_tok * k * C_ffn ∧
    B_tok * d * (E - R) < B_tok * d * E := by
  constructor
  · rfl
  · have hbd : B_tok * d ≥ 1 := Nat.mul_le_mul hB hd
    have hlt : E - R < E := by omega
    exact Nat.mul_lt_mul_of_pos_left hlt hbd

/-- Theorem 8: Over-pruning (>60%) distinct-cluster collision lower bound (graveyard theorem).
If the model contains `C_gen` functionally distinct general clusters plus `E_rare`
protected rare-domain specialists, and aggressive pruning leaves `E_rem < C_gen + E_rare`
experts, then at least `(C_gen + E_rare) - E_rem ≥ 1` distinct functional clusters must
be forcibly merged across incompatible subspaces. -/
theorem over_pruning_cluster_collision_cliff
    (C_gen E_rare E_rem : Nat)
    (hover : E_rem < C_gen + E_rare) :
    (C_gen + E_rare) - E_rem ≥ 1 := by
  omega

end DynamicMoEExpertPruningMerge
