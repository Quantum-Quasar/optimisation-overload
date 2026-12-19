/-!
Formal Verification of DeepSpeed ZeRO-3 Partitioned Parameter Gather-Compute-Release
and Reduce-Scatter (`microsoft/DeepSpeed` ZeRO Stage 3).

Pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`).
Proves:
  1. Exact per-rank memory collapse across ZeRO Stages 0 (DDP), 1, 2, and 3 (`N_d×` reduction).
  2. Exact ring communication volume identities (`ZeRO-3 = 1.5× DDP`, independent of `N_d`;
     `ZeRO-1 = ZeRO-2 = 1.0× DDP`).
  3. Exact algebraic equivalence of shardwise `ReduceScatter` -> local elementwise AdamW update
     -> `AllGather` to global DDP `AllReduce` -> replicated AdamW update.
  4. Layerwise peak-memory bound (with active-layer prefetch buffer) and async prefetch overlap.
-/

namespace DeepSpeedZeRO3

/-! ### Part 1: Exact Per-Rank Persistent Memory Collapse (Mixed-Precision Adam: 16 bytes/param) -/

/-- Mixed-precision Adam persistent memory per rank (in bytes), parameterized by
    data-parallel degree `N_d` and per-rank shard parameter count `S` (`Ψ = N_d * S`):
    - FP16 parameters: 2 bytes/param
    - FP16 gradients:  2 bytes/param
    - FP32 optimizer states (master weights + momentum + variance): 12 bytes/param
    Total replicated DDP memory = 16 * Ψ. -/
def memDDP (N_d S : Nat) : Nat := 16 * (N_d * S)
def memZero1 (N_d S : Nat) : Nat := 4 * (N_d * S) + 12 * S
def memZero2 (N_d S : Nat) : Nat := 2 * (N_d * S) + 14 * S
def memZero3 (S : Nat) : Nat := 16 * S

/-- Theorem 1: ZeRO-3 achieves exact `N_d×` persistent memory collapse vs replicated DDP:
    `N_d * memZero3 S = memDDP N_d S`. -/
theorem zero3_exact_Nd_memory_collapse (N_d S : Nat) :
    N_d * memZero3 S = memDDP N_d S := by
  unfold memZero3 memDDP
  calc N_d * (16 * S)
      = (N_d * 16) * S := by rw [Nat.mul_assoc]
    _ = (16 * N_d) * S := by rw [Nat.mul_comm N_d 16]
    _ = 16 * (N_d * S) := by rw [Nat.mul_assoc]

/-- Theorem 2: Exact cleared-denominator ZeRO-1 memory formula:
    `N_d * memZero1 N_d S = (4 * N_d + 12) * (N_d * S)` (i.e. `(4 + 12/N_d) * Ψ`). -/
theorem zero1_exact_formula (N_d S : Nat) :
    N_d * memZero1 N_d S = (4 * N_d + 12) * (N_d * S) := by
  unfold memZero1
  rw [Nat.mul_add, Nat.add_mul]
  have h1 : N_d * (4 * (N_d * S)) = 4 * N_d * (N_d * S) := by
    rw [← Nat.mul_assoc, Nat.mul_comm N_d 4]
  have h2 : N_d * (12 * S) = 12 * (N_d * S) := by
    rw [← Nat.mul_assoc, Nat.mul_comm N_d 12, Nat.mul_assoc]
  rw [h1, h2]

/-- Theorem 3: Exact cleared-denominator ZeRO-2 memory formula:
    `N_d * memZero2 N_d S = (2 * N_d + 14) * (N_d * S)` (i.e. `(2 + 14/N_d) * Ψ`). -/
theorem zero2_exact_formula (N_d S : Nat) :
    N_d * memZero2 N_d S = (2 * N_d + 14) * (N_d * S) := by
  unfold memZero2
  rw [Nat.mul_add, Nat.add_mul]
  have h1 : N_d * (2 * (N_d * S)) = 2 * N_d * (N_d * S) := by
    rw [← Nat.mul_assoc, Nat.mul_comm N_d 2]
  have h2 : N_d * (14 * S) = 14 * (N_d * S) := by
    rw [← Nat.mul_assoc, Nat.mul_comm N_d 14, Nat.mul_assoc]
  rw [h1, h2]

/-- Theorem 4: Strict Stage-by-Stage Memory Monotonicity for any multi-GPU DP group (`N_d ≥ 2`, `S > 0`):
    `memZero3 < memZero2 < memZero1 < memDDP`. -/
theorem zero_stage_memory_monotonicity (N_d S : Nat) (hN : 2 ≤ N_d) (hS : 0 < S) :
    memZero3 S < memZero2 N_d S ∧
    memZero2 N_d S < memZero1 N_d S ∧
    memZero1 N_d S < memDDP N_d S := by
  unfold memZero3 memZero2 memZero1 memDDP
  have hNS : 2 * S ≤ N_d * S := Nat.mul_le_mul_right S hN
  omega

/-- Theorem 5: Cluster-wide memory conservation — ZeRO-3 eliminates exactly `(N_d - 1) * 16 * Ψ`
    bytes of redundant replicated state across the `N_d`-GPU cluster. -/
theorem zero3_cluster_redundancy_eliminated (N_d S : Nat) (hN : 1 ≤ N_d) :
    N_d * memDDP N_d S - N_d * memZero3 S = (N_d - 1) * memDDP N_d S := by
  rw [zero3_exact_Nd_memory_collapse N_d S]
  have h1 : N_d * memDDP N_d S = (N_d - 1 + 1) * memDDP N_d S := by
    rw [Nat.sub_add_cancel hN]
  rw [h1, Nat.add_mul, Nat.one_mul, Nat.add_sub_cancel]

/-! ### Part 2: Exact Ring Communication Volume Identities -/

/-- Ring AllGather (or ReduceScatter) per-rank communication volume over `Ψ = N_d * S` elements:
    each rank sends/receives `(N_d - 1) * S = ((N_d - 1)/N_d) * Ψ` elements. -/
def ringAllGather (N_d S : Nat) : Nat := (N_d - 1) * S
def ringReduceScatter (N_d S : Nat) : Nat := (N_d - 1) * S

/-- DDP Ring AllReduce = 1 ReduceScatter + 1 AllGather = `2 * (N_d - 1) * S` (`→ 2 Ψ`). -/
def commDDP (N_d S : Nat) : Nat := ringReduceScatter N_d S + ringAllGather N_d S

/-- ZeRO-1 & ZeRO-2 = 1 ReduceScatter (grads) + 1 AllGather (updated params) = `2 * (N_d - 1) * S`. -/
def commZero12 (N_d S : Nat) : Nat := ringReduceScatter N_d S + ringAllGather N_d S

/-- ZeRO-3 = 1 AllGather (fwd) + 1 AllGather (bwd) + 1 ReduceScatter (grads) = `3 * (N_d - 1) * S` (`→ 3 Ψ`). -/
def commZero3 (N_d S : Nat) : Nat :=
  ringAllGather N_d S + ringAllGather N_d S + ringReduceScatter N_d S

/-- Theorem 6: Exact `1.5×` Communication Identity — `2 * commZero3 = 3 * commDDP` for ALL `N_d, S`,
    completely independent of data-parallel world size `N_d`. -/
theorem zero3_comm_exact_1_5x_ddp (N_d S : Nat) :
    2 * commZero3 N_d S = 3 * commDDP N_d S := by
  unfold commZero3 commDDP ringAllGather ringReduceScatter
  omega

/-- Theorem 7: ZeRO-1 and ZeRO-2 incur zero extra communication over DDP (`1.0×`). -/
theorem zero12_comm_equals_ddp (N_d S : Nat) :
    commZero12 N_d S = commDDP N_d S := rfl

/-- Theorem 8: The exact communication overhead of ZeRO-3 over DDP is precisely one `AllGather`
    (the backward-pass parameter re-gather). -/
theorem zero3_comm_overhead_exact (N_d S : Nat) :
    commZero3 N_d S - commDDP N_d S = ringAllGather N_d S := by
  unfold commZero3 commDDP ringAllGather ringReduceScatter
  omega

/-! ### Part 3: Exact Algebraic Equivalence of Sharded ZeRO-3 Step to Global DDP Step -/

/-- `AllGather` over sharded rank buffers is exact concatenation (`List.flatten`). -/
def allGather (shards : List (List Int)) : List Int := shards.flatten

/-- Elementwise binary vector operation (models gradient accumulation or elementwise AdamW update). -/
def zipOp (f : Int → Int → Int) : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => f x y :: zipOp f xs ys

/-- Shardwise binary operation executed independently in parallel on each rank's local shard. -/
def shardZipOp (f : Int → Int → Int) : List (List Int) → List (List Int) → List (List Int)
  | [], _ => []
  | _, [] => []
  | sx :: sxs, sy :: sys => zipOp f sx sy :: shardZipOp f sxs sys

/-- Helper: `zipOp f` distributes over list append when left operands have equal length. -/
theorem zipOp_append (f : Int → Int → Int) :
    ∀ (a b c d : List Int), a.length = c.length →
      zipOp f (a ++ b) (c ++ d) = zipOp f a c ++ zipOp f b d
  | [], b, [], d, _ => rfl
  | x :: xs, b, y :: ys, d, hlen => by
    simp only [List.length_cons] at hlen
    have ht : xs.length = ys.length := by omega
    simp only [List.cons_append, zipOp]
    rw [zipOp_append f xs b ys d ht]
  | [], _, _ :: _, _, hlen => by simp at hlen
  | _ :: _, _, [], _, hlen => by simp at hlen

/-- Theorem 9: `AllGather` commutes with elementwise unary operations on shards. -/
theorem allGather_map_commutes (f : Int → Int) :
    ∀ (shards : List (List Int)),
      allGather (shards.map (List.map f)) = (allGather shards).map f
  | [] => rfl
  | s :: ss => by
    simp only [allGather, List.map_cons, List.flatten_cons, List.map_append]
    have ih := allGather_map_commutes f ss
    unfold allGather at ih
    rw [ih]

/-- Theorem 10: `AllGather` commutes with shardwise binary operations (e.g., local AdamW update)
    whenever parameter shards and gradient shards have matching per-rank lengths. -/
theorem allGather_shardZipOp_commutes (f : Int → Int → Int) :
    ∀ (w_shards g_shards : List (List Int)),
      w_shards.map List.length = g_shards.map List.length →
      allGather (shardZipOp f w_shards g_shards) =
        zipOp f (allGather w_shards) (allGather g_shards)
  | [], [], _ => rfl
  | ws :: wss, gs :: gss, hlen => by
    simp only [List.map_cons, List.cons.injEq] at hlen
    have ⟨hl_head, hl_tail⟩ := hlen
    simp only [allGather, shardZipOp, List.flatten_cons]
    rw [zipOp_append f ws wss.flatten gs gss.flatten hl_head]
    have ih := allGather_shardZipOp_commutes f wss gss hl_tail
    unfold allGather at ih
    rw [ih]
  | [], _ :: _, hlen => by simp at hlen
  | _ :: _, [], hlen => by simp at hlen

/-- Sum a list of equal-length vectors elementwise (models global AllReduce over `N_d` ranks). -/
def sumVecs : List (List Int) → List Int
  | [] => []
  | [v] => v
  | v :: vs => zipOp (· + ·) v (sumVecs vs)

/-- Sum a list of sharded gradient replicas across ranks (models ReduceScatter across `N_d` ranks). -/
def reduceScatterShards : List (List (List Int)) → List (List Int)
  | [] => []
  | [s] => s
  | s :: ss => shardZipOp (· + ·) s (reduceScatterShards ss)

/-- Helper: `reduceScatterShards` preserves shard lengths. -/
theorem reduceScatterShards_lengths :
    ∀ (replicas : List (List (List Int))) (lens : List Nat),
      replicas ≠ [] →
      (∀ r, r ∈ replicas → r.map List.length = lens) →
      (reduceScatterShards replicas).map List.length = lens
  | [], _, hne, _ => absurd rfl hne
  | [s], _, _, hall => hall s List.mem_cons_self
  | s :: s2 :: ss, lens, _, hall => by
    have hs : s.map List.length = lens := hall s List.mem_cons_self
    have hrest : ∀ r, r ∈ s2 :: ss → r.map List.length = lens :=
      fun r hr => hall r (List.mem_cons_of_mem s hr)
    have hih := reduceScatterShards_lengths (s2 :: ss) lens (List.cons_ne_nil _ _) hrest
    simp only [reduceScatterShards]
    -- Show shardZipOp preserves shard lengths when both sides have lengths = lens
    have hzip_len : ∀ (a b : List (List Int)),
        a.map List.length = b.map List.length →
        (shardZipOp (· + ·) a b).map List.length = a.map List.length := by
      intro a
      induction a with
      | nil =>
        intro b hb
        cases b with
        | nil => rfl
        | cons _ _ => simp at hb
      | cons x xs ihx =>
        intro b hb
        cases b with
        | nil => simp at hb
        | cons y ys =>
          simp only [List.map_cons, List.cons.injEq] at hb
          simp only [shardZipOp, List.map_cons, List.cons.injEq]
          constructor
          · have hz : ∀ (u v : List Int), u.length = v.length → (zipOp (· + ·) u v).length = u.length := by
              intro u
              induction u with
              | nil => intro v hv; cases v <;> simp [zipOp] at hv ⊢
              | cons p ps ihp =>
                intro v hv
                cases v with
                | nil => simp at hv
                | cons q qs =>
                  simp only [List.length_cons] at hv
                  simp only [zipOp, List.length_cons]
                  exact congrArg Nat.succ (ihp qs (by omega))
            exact hz x y hb.1
          · exact ihx ys hb.2
    rw [hzip_len s (reduceScatterShards (s2 :: ss)) (hs.trans hih.symm), hs]

/-- Theorem 11: Exact `ReduceScatter` + `AllGather` = Global `AllReduce` Equivalence —
    Reducing sharded gradients across ranks and gathering equals gathering each rank's full
    gradient and performing global `AllReduce`. -/
theorem reduceScatter_allGather_eq_allReduce :
    ∀ (replicas : List (List (List Int))) (lens : List Nat),
      replicas ≠ [] →
      (∀ r, r ∈ replicas → r.map List.length = lens) →
      allGather (reduceScatterShards replicas) = sumVecs (replicas.map allGather)
  | [], _, hne, _ => absurd rfl hne
  | [s], _, _, _ => rfl
  | s :: s2 :: ss, lens, _, hall => by
    have hs : s.map List.length = lens := hall s List.mem_cons_self
    have hrest : ∀ r, r ∈ s2 :: ss → r.map List.length = lens :=
      fun r hr => hall r (List.mem_cons_of_mem s hr)
    have hlen_rest := reduceScatterShards_lengths (s2 :: ss) lens (List.cons_ne_nil _ _) hrest
    have hih := reduceScatter_allGather_eq_allReduce (s2 :: ss) lens (List.cons_ne_nil _ _) hrest
    simp only [reduceScatterShards, List.map_cons, sumVecs]
    rw [allGather_shardZipOp_commutes (· + ·) s (reduceScatterShards (s2 :: ss)) (hs.trans hlen_rest.symm)]
    rw [hih]
    rfl

/-- Theorem 12: End-to-End ZeRO-3 Step Equivalence to Replicated DDP —
    For ANY elementwise optimizer update `optStep : Int → Int → Int` (e.g., AdamW),
    running `ReduceScatter` -> local shardwise `optStep` -> `AllGather` yields the EXACT
    same global parameters as DDP `AllReduce` -> replicated `optStep`! -/
theorem zero3_step_exact_ddp_equivalence
    (optStep : Int → Int → Int)
    (w_shards : List (List Int))
    (grad_replicas : List (List (List Int)))
    (lens : List Nat)
    (hne : grad_replicas ≠ [])
    (hw : w_shards.map List.length = lens)
    (hg : ∀ r, r ∈ grad_replicas → r.map List.length = lens) :
    allGather (shardZipOp optStep w_shards (reduceScatterShards grad_replicas)) =
      zipOp optStep (allGather w_shards) (sumVecs (grad_replicas.map allGather)) := by
  have hlen_g := reduceScatterShards_lengths grad_replicas lens hne hg
  rw [allGather_shardZipOp_commutes optStep w_shards (reduceScatterShards grad_replicas) (hw.trans hlen_g.symm)]
  rw [reduceScatter_allGather_eq_allReduce grad_replicas lens hne hg]

/-! ### Part 4: Layerwise Peak Memory & Prefetch Overlap Bounds -/

/-- Theorem 13: Layerwise Gather-Compute-Release Peak Memory strictly beats DDP —
    Even with a transient active-layer + 1-layer prefetch buffer of `4 * L_max` bytes,
    ZeRO-3 peak memory `16 * S + 4 * L_max < memDDP N_d S` whenever `4 * L_max < 16 * (N_d - 1) * S`. -/
theorem zero3_layerwise_peak_beats_ddp (N_d S L_max : Nat)
    (hN : 2 ≤ N_d)
    (hL : 4 * L_max < 16 * (N_d - 1) * S) :
    memZero3 S + 4 * L_max < memDDP N_d S := by
  unfold memZero3 memDDP
  have hsplit : 16 * (N_d * S) = 16 * S + 16 * (N_d - 1) * S := by
    have h1 : N_d = 1 + (N_d - 1) := by omega
    conv => lhs; rw [h1, Nat.add_mul, Nat.one_mul, Nat.mul_add, ← Nat.mul_assoc]
  omega

/-- Theorem 14: Async Prefetch Overlap Hides Communication —
    Overlapping next-layer `AllGather` (`t_comm`) with current-layer compute (`t_comp`)
    strictly reduces wall time below blocking execution (`max t_comp t_comm < t_comp + t_comm`)
    whenever both are positive, and completely hides communication when `t_comm ≤ t_comp`. -/
theorem prefetch_overlap_latency_bound (t_comp t_comm : Nat)
    (hc : 0 < t_comp) (hm : 0 < t_comm) :
    max t_comp t_comm < t_comp + t_comm ∧
    (t_comm ≤ t_comp → max t_comp t_comm = t_comp) := by
  constructor
  · by_cases h : t_comp ≤ t_comm
    · rw [Nat.max_eq_right h]; omega
    · rw [Nat.max_eq_left (Nat.le_of_not_ge h)]; omega
  · intro hle
    exact Nat.max_eq_left hle

end DeepSpeedZeRO3
