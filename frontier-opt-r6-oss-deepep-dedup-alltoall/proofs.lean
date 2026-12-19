/-!
Formal Verification of DeepEP Hierarchical Node-Deduplicated All-to-All MoE Dispatch & Combine.
Pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`).

Models the two-level scale-out (RDMA/IB) + scale-up (NVLink) communication pattern extracted from
`deepseek-ai/DeepEP` (`hybrid_dispatch.cuh` and `hybrid_combine.cuh`):
  - Dispatch: each token is sent ONCE per distinct destination node over slow inter-node IB/RDMA
    (`ncclTeamTagRail`), then fanned out locally to target GPUs over fast intra-node NVLink
    (`ncclTeamTagLsa`).
  - Combine: expert outputs for a token on the same remote node are pre-reduced locally over NVLink
    before returning ONE partial sum per node over IB/RDMA to the source rank.
-/

namespace DeepEPDedup

/-- Deduplicate a list of destination node IDs while preserving first-occurrence order. -/
def dedupNodes : List Nat → List Nat
  | [] => []
  | x :: xs =>
    let rest := dedupNodes xs
    if x ∈ rest then rest else x :: rest

/-- Count how many elements of `xs` equal `target`. -/
def countOcc (target : Nat) : List Nat → Nat
  | [] => 0
  | x :: xs => (if x = target then 1 else 0) + countOcc target xs

/-- Theorem 1: Deduplicating destination nodes preserves exact membership (zero dropped targets). -/
theorem dedup_mem_iff (xs : List Nat) (n : Nat) :
    n ∈ dedupNodes xs ↔ n ∈ xs := by
  induction xs with
  | nil => simp [dedupNodes]
  | cons x xs ih =>
    simp only [dedupNodes]
    split
    · rename_i h_in
      constructor
      · intro h
        exact List.mem_cons_of_mem x (ih.mp h)
      · intro h
        cases h with
        | head => exact h_in
        | tail _ h_tail => exact ih.mpr h_tail
    · constructor
      · intro h
        cases h with
        | head => exact List.mem_cons_self
        | tail _ h_tail => exact List.mem_cons_of_mem x (ih.mp h_tail)
      · intro h
        cases h with
        | head => exact List.mem_cons_self
        | tail _ h_tail => exact List.mem_cons_of_mem x (ih.mpr h_tail)

/-- Theorem 2: Deduplicated inter-node send count never exceeds flat top-k send count. -/
theorem dedup_count_le_len (xs : List Nat) :
    (dedupNodes xs).length ≤ xs.length := by
  induction xs with
  | nil => simp [dedupNodes]
  | cons x xs ih =>
    simp only [dedupNodes]
    split
    · exact Nat.le_trans ih (Nat.le_succ _)
    · simp only [List.length_cons]
      exact Nat.succ_le_succ ih

/-- Helper: Predicate stating a list has no duplicate elements. -/
def NoDup : List Nat → Prop
  | [] => True
  | x :: xs => x ∉ xs ∧ NoDup xs

/-- Helper: `dedupNodes` always produces a duplicate-free list. -/
theorem dedup_nodup (xs : List Nat) : NoDup (dedupNodes xs) := by
  induction xs with
  | nil => trivial
  | cons x xs ih =>
    simp only [dedupNodes]
    split
    · exact ih
    · rename_i h_not_in
      exact ⟨h_not_in, ih⟩

/-- Helper: Remove one occurrence of `a` from a list. -/
def eraseFirst (a : Nat) : List Nat → List Nat
  | [] => []
  | x :: xs => if x = a then xs else x :: eraseFirst a xs

theorem mem_eraseFirst_of_ne {a b : Nat} {xs : List Nat} (hne : b ≠ a) (hmem : b ∈ xs) :
    b ∈ eraseFirst a xs := by
  induction xs with
  | nil => cases hmem
  | cons x xs ih =>
    simp only [eraseFirst]
    split
    · rename_i heq
      cases hmem with
      | head => exact absurd heq hne
      | tail _ htail => exact htail
    · cases hmem with
      | head => exact List.mem_cons_self
      | tail _ htail => exact List.mem_cons_of_mem x (ih htail)

theorem length_eraseFirst_lt {a : Nat} {xs : List Nat} (hmem : a ∈ xs) :
    (eraseFirst a xs).length + 1 = xs.length := by
  induction xs with
  | nil => cases hmem
  | cons x xs ih =>
    simp only [eraseFirst]
    split
    · simp
    · rename_i hne
      cases hmem with
      | head => exact absurd rfl hne
      | tail _ htail =>
        have h := ih htail
        simp [List.length_cons]
        omega

/-- Helper: A duplicate-free list whose elements all belong to `ys` has length ≤ `ys.length`. -/
theorem nodup_length_le_of_subset :
    ∀ (xs ys : List Nat), NoDup xs → (∀ a, a ∈ xs → a ∈ ys) → xs.length ≤ ys.length
  | [], _, _, _ => Nat.zero_le _
  | x :: xs, ys, ⟨hx_notin, hnd⟩, hsub => by
    have hx_in_ys : x ∈ ys := hsub x List.mem_cons_self
    have hsub' : ∀ a, a ∈ xs → a ∈ eraseFirst x ys := by
      intro a ha
      have hne : a ≠ x := fun heq => hx_notin (heq ▸ ha)
      exact mem_eraseFirst_of_ne hne (hsub a (List.mem_cons_of_mem x ha))
    have hrec := nodup_length_le_of_subset xs (eraseFirst x ys) hnd hsub'
    have hlen := length_eraseFirst_lt hx_in_ys
    simp only [List.length_cons]
    omega

/-- Helper: `a ∈ List.range N` whenever `a < N`. -/
theorem mem_range_of_lt {a N : Nat} (h : a < N) : a ∈ List.range N := by
  exact List.mem_range.mpr h

/-- Theorem 3: Deduplicated inter-node send count is bounded by the cluster node count `N`. -/
theorem dedup_count_le_num_nodes (xs : List Nat) (N : Nat)
    (hbound : ∀ n, n ∈ xs → n < N) :
    (dedupNodes xs).length ≤ N := by
  have hsub : ∀ a, a ∈ dedupNodes xs → a ∈ List.range N := by
    intro a ha
    have ha_xs : a ∈ xs := (dedup_mem_iff xs a).mp ha
    exact mem_range_of_lt (hbound a ha_xs)
  have hle := nodup_length_le_of_subset (dedupNodes xs) (List.range N) (dedup_nodup xs) hsub
  rw [List.length_range] at hle
  exact hle

/-- Theorem 4: Combined upper bound: deduplicated inter-node sends ≤ `min(k, N_nodes)`. -/
theorem dedup_count_le_min_k_N (xs : List Nat) (N : Nat)
    (hbound : ∀ n, n ∈ xs → n < N) :
    (dedupNodes xs).length ≤ min xs.length N := by
  exact Nat.le_min.mpr ⟨dedup_count_le_len xs, dedup_count_le_num_nodes xs N hbound⟩

/-- Predicate: a list contains at least one duplicate element (two experts share a node). -/
def HasDuplicate : List Nat → Prop
  | [] => False
  | x :: xs => x ∈ xs ∨ HasDuplicate xs

/-- Theorem 5: Strict inter-node send savings (`< k`) whenever two routed experts share a node. -/
theorem strict_ib_savings_on_shared_node (xs : List Nat) (hdup : HasDuplicate xs) :
    (dedupNodes xs).length < xs.length := by
  induction xs with
  | nil => cases hdup
  | cons x xs ih =>
    simp only [dedupNodes]
    cases hdup with
    | inl hx_in =>
      have hx_dedup : x ∈ dedupNodes xs := (dedup_mem_iff xs x).mpr hx_in
      simp only [hx_dedup, ↓reduceIte]
      have hle := dedup_count_le_len xs
      simp only [List.length_cons]
      omega
    | inr hdup_tail =>
      have hlt := ih hdup_tail
      split
      · simp only [List.length_cons]
        omega
      · simp only [List.length_cons]
        omega

/-- Theorem 6: Pigeonhole strict savings — whenever `N_nodes < k`, deduplication strictly beats flat All-to-All. -/
theorem pigeonhole_strict_savings (xs : List Nat) (N : Nat)
    (hbound : ∀ n, n ∈ xs → n < N) (hlt : N < xs.length) :
    (dedupNodes xs).length < xs.length := by
  have hle := dedup_count_le_num_nodes xs N hbound
  omega

/-- Theorem 7: Maximum deduplication factor bound — if each node holds at most `G_node` routed
    experts (`k ≤ d * G_node`), and `d ≥ 1`, then `k ≤ d * min(k, G_node)`. -/
theorem max_dedup_factor_bound (k d G_node : Nat)
    (hd : 1 ≤ d) (hcap : k ≤ d * G_node) :
    k ≤ d * min k G_node := by
  by_cases h : k ≤ G_node
  · rw [Nat.min_eq_left h]
    have h1 : 1 * k ≤ d * k := Nat.mul_le_mul_right k hd
    simpa using h1
  · rw [Nat.min_eq_right (Nat.le_of_not_ge h)]
    exact hcap

/-- Flat combine: sum all routed expert outputs `(node_id, output_val)` directly. -/
def flatCombine : List (Nat × Int) → Int
  | [] => 0
  | (_, v) :: xs => v + flatCombine xs

/-- Sum all expert outputs belonging to a specific node `n` (intra-node NVLink pre-reduction). -/
def nodeLocalSum (n : Nat) : List (Nat × Int) → Int
  | [] => 0
  | (m, v) :: xs => (if m = n then v else 0) + nodeLocalSum n xs

/-- Sum the per-node pre-reduced values across a list of unique destination nodes (inter-node RDMA return). -/
def sumOverNodes (items : List (Nat × Int)) : List Nat → Int
  | [] => 0
  | n :: ns => nodeLocalSum n items + sumOverNodes items ns

/-- Hierarchical two-level combine: intra-node NVLink pre-reduction + inter-node RDMA reduction. -/
def hierarchicalCombine (items : List (Nat × Int)) : Int :=
  sumOverNodes items (dedupNodes (items.map Prod.fst))

theorem nodeLocalSum_zero_of_notin {n : Nat} {items : List (Nat × Int)}
    (hnotin : n ∉ items.map Prod.fst) :
    nodeLocalSum n items = 0 := by
  induction items with
  | nil => rfl
  | cons p xs ih =>
    cases p with
    | mk m v =>
      simp only [List.map_cons] at hnotin
      have hne : m ≠ n := fun heq => hnotin (heq ▸ List.mem_cons_self)
      have htail : n ∉ xs.map Prod.fst := fun h => hnotin (List.mem_cons_of_mem m h)
      simp only [nodeLocalSum, hne, ↓reduceIte, Int.zero_add]
      exact ih htail

theorem sumOverNodes_cons_item (m : Nat) (v : Int) (xs : List (Nat × Int)) (ns : List Nat)
    (hnd : NoDup ns) :
    sumOverNodes ((m, v) :: xs) ns =
      (if m ∈ ns then v else 0) + sumOverNodes xs ns := by
  induction ns with
  | nil => simp [sumOverNodes]
  | cons n ns ih =>
    have ⟨hn_notin, hnd_tail⟩ := hnd
    simp only [sumOverNodes, nodeLocalSum]
    by_cases hmn : m = n
    · subst hmn
      have h_in : m ∈ m :: ns := List.mem_cons_self
      simp only [↓reduceIte, h_in]
      have hrec := ih hnd_tail
      simp only [hn_notin, ↓reduceIte, Int.zero_add] at hrec
      rw [hrec]
      omega
    · have hrec := ih hnd_tail
      rw [hrec]
      by_cases h_in_tail : m ∈ ns
      · have h_in : m ∈ n :: ns := List.mem_cons_of_mem n h_in_tail
        simp only [hmn, ↓reduceIte, Int.zero_add, h_in_tail, h_in]
        omega
      · have h_not_in : m ∉ n :: ns := by
          intro h
          cases h with
          | head => exact hmn rfl
          | tail _ ht => exact h_in_tail ht
        simp only [hmn, ↓reduceIte, Int.zero_add, h_in_tail, h_not_in]

/-- Theorem 8: Exact Combine-Reduction Equivalence — two-level NVLink pre-reduction followed by
    deduplicated RDMA return produces the exact same output as flat k-way All-to-All combine. -/
theorem combine_reduction_equivalence (items : List (Nat × Int)) :
    hierarchicalCombine items = flatCombine items := by
  unfold hierarchicalCombine
  induction items with
  | nil => simp [dedupNodes, sumOverNodes, flatCombine]
  | cons p xs ih =>
    cases p with
    | mk m v =>
      simp only [List.map_cons, dedupNodes, flatCombine]
      split
      · rename_i hm_in
        have hstep := sumOverNodes_cons_item m v xs (dedupNodes (xs.map Prod.fst))
          (dedup_nodup (xs.map Prod.fst))
        rw [hstep]
        simp only [hm_in, ↓reduceIte]
        rw [ih]
      · rename_i hm_notin
        have hnd : NoDup (m :: dedupNodes (xs.map Prod.fst)) :=
          ⟨hm_notin, dedup_nodup (xs.map Prod.fst)⟩
        have hstep := sumOverNodes_cons_item m v xs (m :: dedupNodes (xs.map Prod.fst)) hnd
        rw [hstep]
        have hmem : m ∈ m :: dedupNodes (xs.map Prod.fst) := List.mem_cons_self
        simp only [hmem, ↓reduceIte, sumOverNodes]
        have hnotin_xs : m ∉ xs.map Prod.fst :=
          fun h => hm_notin ((dedup_mem_iff (xs.map Prod.fst) m).mpr h)
        rw [nodeLocalSum_zero_of_notin hnotin_xs, Int.zero_add, ih]

/-- Weighted expert outputs: `(node_id, gate_weight, expert_output)`. -/
def applyWeights : List (Nat × Int × Int) → List (Nat × Int)
  | [] => []
  | (n, w, y) :: xs => (n, w * y) :: applyWeights xs

/-- Theorem 9: Exact weighted MoE combine equivalence under router gate weights `w_i`. -/
theorem weighted_combine_equivalence (routed : List (Nat × Int × Int)) :
    hierarchicalCombine (applyWeights routed) = flatCombine (applyWeights routed) :=
  combine_reduction_equivalence (applyWeights routed)

/-- Theorem 10: NVLink/IB Bandwidth Ratio Latency Dominance —
    Two-level latency `d / B_ib + k / B_nvlink` strictly beats flat RDMA latency `k / B_ib`
    (cross-multiplied exact form: `d * B_nvlink + k * B_ib < k * B_nvlink`) whenever
    `(k - d) * B_nvlink > k * B_ib`, i.e., `B_nvlink / B_ib > k / (k - d)`. -/
theorem nvlink_ib_latency_dominance (k d B_ib B_nvlink : Nat)
    (hd_lt : d < k)
    (hbw_ratio : k * B_ib < (k - d) * B_nvlink) :
    d * B_nvlink + k * B_ib < k * B_nvlink := by
  have hsub : d * B_nvlink + (k - d) * B_nvlink = k * B_nvlink := by
    rw [← Nat.add_mul, Nat.add_sub_cancel' (Nat.le_of_lt hd_lt)]
  omega

/-- Theorem 11: Under realistic NVLink/IB ratio (`B_nvlink ≥ 5 * B_ib` and `B_ib > 0`, e.g. 450–900 GB/s
    NVLink vs 50 GB/s IB = 9x–18x), any deduplication of at least 25% (`4 * d ≤ 3 * k` with `k > 0`)
    guarantees strict latency improvement even WITHOUT overlapping IB and NVLink stages! -/
theorem realistic_nvlink_ratio_strict_speedup (k d B_ib B_nvlink : Nat)
    (hk : 0 < k) (hib : 0 < B_ib)
    (hratio : 5 * B_ib ≤ B_nvlink)
    (hdedup : 4 * d ≤ 3 * k) :
    d * B_nvlink + k * B_ib < k * B_nvlink := by
  have hd_lt : d < k := by omega
  have h1 : k ≤ 4 * (k - d) := by omega
  have h2 : k * B_ib ≤ 4 * (k - d) * B_ib := Nat.mul_le_mul_right B_ib h1
  have h3 : 4 * (k - d) * B_ib < 5 * (k - d) * B_ib := by
    have hkd : 0 < k - d := by omega
    have hpos : 0 < (k - d) * B_ib := Nat.mul_pos hkd hib
    rw [Nat.mul_assoc 4 (k - d) B_ib, Nat.mul_assoc 5 (k - d) B_ib]
    omega
  have h4 : 5 * (k - d) * B_ib ≤ (k - d) * B_nvlink := by
    have hassoc : 5 * (k - d) * B_ib = (k - d) * (5 * B_ib) := by
      rw [Nat.mul_comm 5 (k - d), Nat.mul_assoc]
    rw [hassoc]
    exact Nat.mul_le_mul_left (k - d) hratio
  have hbw : k * B_ib < (k - d) * B_nvlink := Nat.lt_of_le_of_lt h2 (Nat.lt_of_lt_of_le h3 h4)
  exact nvlink_ib_latency_dominance k d B_ib B_nvlink hd_lt hbw

/-- Batch total inter-node sends across all tokens. -/
def batchDedupSends : List (List Nat) → Nat
  | [] => 0
  | t :: ts => (dedupNodes t).length + batchDedupSends ts

def batchFlatSends : List (List Nat) → Nat
  | [] => 0
  | t :: ts => t.length + batchFlatSends ts

/-- Theorem 12: Batch-level inter-node IB traffic bound — deduplicated batch IB bytes
    are always ≤ flat batch IB bytes. -/
theorem batch_ib_bytes_le (batch : List (List Nat)) (payloadBytes : Nat) :
    batchDedupSends batch * payloadBytes ≤ batchFlatSends batch * payloadBytes := by
  have hle : batchDedupSends batch ≤ batchFlatSends batch := by
    induction batch with
    | nil => simp [batchDedupSends, batchFlatSends]
    | cons t ts ih =>
      simp only [batchDedupSends, batchFlatSends]
      exact Nat.add_le_add (dedup_count_le_len t) ih
  exact Nat.mul_le_mul_right payloadBytes hle

/-- Theorem 13: DeepSeek-V3 M-node-limited routing strictly caps inter-node IB traffic
    below flat top-k whenever `M < k` and `payloadBytes > 0`. -/
theorem node_limited_routing_strict_ib_cap (d M k payloadBytes : Nat)
    (hM : d ≤ M) (hMk : M < k) (hB : 0 < payloadBytes) :
    d * payloadBytes < k * payloadBytes := by
  have hd_lt : d < k := Nat.lt_of_le_of_lt hM hMk
  exact Nat.mul_lt_mul_of_pos_right hd_lt hB

end DeepEPDedup
