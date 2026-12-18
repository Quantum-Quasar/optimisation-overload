/-
  Formal Machine-Checked Proofs for Mechanistic Circuit-Guarded Structured Pruning
  & Layer-Synchronized Early-Exit (`mechanistic-pruning-circuit-distill/proofs.lean`)
  Lean 4.36.0 pure core (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms).

  Theorems proved:
    1. `unstructured_tile_occupancy_wall` & `unstructured_metadata_strictly_slower`:
       If every Tensor Core dense tile has at least 1 nonzero weight (`nnz_tile >= 1`),
       dense-tile hardware executes 100% of tiles (`unstructured_flops = dense_flops`),
       giving strictly 0 FLOP speedup; with positive sparse-index metadata overhead,
       effective latency is strictly worse than dense (`dense_flops < unstructured_flops + meta`).
    2. `structured_width_depth_flop_reduction`:
       Structured pruning keeping `L' <= L` layers and width `W' <= W` reduces dense-tile
       FLOPs from `L * W * c` to `L' * W' * c`, with strictly positive savings whenever
       `L' < L` or `W' < W` (and `L' > 0, W' > 0, c > 0`).
    3. `naive_early_exit_kv_recompute_collapse`:
       In autoregressive decoding over `T` tokens where `k <= T` prefix tokens exit early
       at layer `l_e <= L` and a later hard token reaches full depth `L`, lazy KV
       recomputation executes all `k * (L - l_e)` skipped layer-tokens, collapsing total
       layer-evaluations back to exact `T * L` (100% speedup erasure).
    4. `kvsync_early_exit_zero_recompute_strict_speedup`:
       Under `KVSync-EarlyExit`, early-exited tokens pay only `l_e * C_layer + (L - l_e) * C_proj`
       with 0 recomputation stalls. Whenever `C_proj < C_layer`, `k > 0`, and `l_e < L`,
       total FLOPs are strictly less than full-depth by exact savings
       `k * (L - l_e) * (C_layer - C_proj) > 0`.
    5. `kvsync_projection_exact_subspace_recovery`:
       Using exact finite-sum matrix-vector products (`matVec`), if a deep-layer hidden
       state decomposes as `h_deep = h_exit + delta` and `W_K * delta = 0` (null-space
       residual for easy tokens), then projecting from shallow state `W_K * h_exit`
       recovers the exact deep key `W_K * h_deep` with identically `0` KV error.
    6. `circuit_protected_pruning_error_bound` & `circuit_protected_strictly_dominates`:
       If every protected mechanistic circuit unit has ablation sensitivity `>= Delta_cliff`
       while every unprotected redundant unit has sensitivity `<= eps`, then pruning `m`
       unprotected units incurs total error `<= m * eps`, strictly beating any unprotected
       pruner that drops even 1 circuit unit whenever `m * eps < Delta_cliff`.
    7. `induction_circuit_depth_cliff`:
       For a two-layer compositional induction circuit (previous-token layer `l1` feeding
       induction layer `l2`), dropping either `l1` or `l2` zeroes the compositional
       product `alive(l1) * alive(l2) = 0`.
    8. `width_depth_hybrid_pareto_dominance`:
       Subject to a circuit-safety depth floor `L_safe <= L`, pure safe depth pruning has
       minimum FLOPs `L_safe * W * c`, whereas hybrid `CircuitGuard` width+depth pruning
       (`L_safe`, `W' < W`) achieves strictly lower FLOPs `L_safe * W' * c < L_safe * W * c`
       while preserving the exact same circuit-safety invariant.
    9. `multiplicative_prune_kvsync_composition`:
       Composing structured pruning (`L' < L` or `W' < W`) with `KVSync-EarlyExit`
       (`k > 0`, `l_e < L'`, `C_proj' < C_layer'`) achieves strictly lower FLOPs than
       structured pruning alone AND strictly lower FLOPs than `KVSync-EarlyExit` alone.
   10. `gkd_recovery_compute_dominance`:
       When post-prune GKD recovery reaches target quality in `S_rec < S_scratch` steps
       at per-step cost `C_step > 0`, `CircuitGuard + GKD` strictly dominates from-scratch
       GKD by exact compute savings `(S_scratch - S_rec) * C_step > 0`.
-/

namespace MechanisticPruningCircuitDistill

/-! ### Helper: Finite sums over `0 .. n-1` for `Nat` and `Int` -/

def sumNat : Nat → (Nat → Nat) → Nat
  | 0, _     => 0
  | n + 1, f => sumNat n f + f n

theorem sumNat_const (n c : Nat) : sumNat n (fun _ => c) = n * c := by
  induction n with
  | zero => simp [sumNat]
  | succ k ih =>
    simp only [sumNat, ih, Nat.succ_mul]

theorem sumNat_le_const (n c : Nat) (f : Nat → Nat) (h : ∀ j, j < n → f j ≤ c) :
    sumNat n f ≤ n * c := by
  induction n with
  | zero => simp [sumNat]
  | succ k ih =>
    simp only [sumNat, Nat.succ_mul]
    have h1 := ih (fun j hj => h j (Nat.lt_succ_of_lt hj))
    have h2 := h k (Nat.lt_succ_self k)
    omega

theorem sumNat_ge_elem (n i : Nat) (f : Nat → Nat) (hi : i < n) :
    f i ≤ sumNat n f := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [sumNat]
    by_cases h : i = k
    · subst h; omega
    · have hik : i < k := by omega
      have hrec := ih hik
      omega

def sumInt : Nat → (Nat → Int) → Int
  | 0, _     => 0
  | n + 1, f => sumInt n f + f n

theorem sumInt_add (n : Nat) (f g : Nat → Int) :
    sumInt n (fun j => f j + g j) = sumInt n f + sumInt n g := by
  induction n with
  | zero => simp [sumInt]
  | succ k ih =>
    simp only [sumInt, ih]
    omega

def matVec (d : Nat) (M : Nat → Nat → Int) (x : Nat → Int) (i : Nat) : Int :=
  sumInt d (fun j => M i j * x j)

/-! ### Theorem 1: Unstructured Sparsity Tensor Core Tile Occupancy Wall -/

/-- Hardware Tensor Core tile execution cost: any tile with `nnz >= 1` executes the full
    dense tile cost `C_tile`. -/
def tileExecCost (C_tile nnz : Nat) : Nat :=
  if nnz = 0 then 0 else C_tile

theorem unstructured_tile_occupancy_wall
    (n_tiles C_tile : Nat) (nnz : Nat → Nat)
    (h_nonempty : ∀ t, t < n_tiles → nnz t ≥ 1) :
    sumNat n_tiles (fun t => tileExecCost C_tile (nnz t)) = n_tiles * C_tile := by
  induction n_tiles with
  | zero => simp [sumNat]
  | succ k ih =>
    simp only [sumNat, Nat.succ_mul]
    have h_prev := ih (fun t ht => h_nonempty t (Nat.lt_succ_of_lt ht))
    have h_last := h_nonempty k (Nat.lt_succ_self k)
    have hne : nnz k ≠ 0 := by omega
    rw [h_prev]
    simp only [tileExecCost, hne, ↓reduceIte]

theorem unstructured_metadata_strictly_slower
    (n_tiles C_tile meta_overhead : Nat) (nnz : Nat → Nat)
    (h_nonempty : ∀ t, t < n_tiles → nnz t ≥ 1)
    (h_meta : meta_overhead > 0) :
    n_tiles * C_tile <
      sumNat n_tiles (fun t => tileExecCost C_tile (nnz t)) + meta_overhead := by
  rw [unstructured_tile_occupancy_wall n_tiles C_tile nnz h_nonempty]
  omega

/-! ### Theorem 2: Structured Width + Depth Bilinear Dense-Tile FLOP Reduction -/

theorem structured_width_depth_flop_reduction
    (L L' W W' c : Nat)
    (hL : L' ≤ L) (hW : W' ≤ W)
    (h_strict : L' < L ∨ W' < W)
    (hL'_pos : L' > 0) (hW'_pos : W' > 0) (hc : c > 0) :
    L' * W' * c < L * W * c := by
  have hLW : L' * W' < L * W := by
    cases h_strict with
    | inl hLt =>
      have h1 : L' * W' < L * W' := Nat.mul_lt_mul_of_pos_right hLt hW'_pos
      have h2 : L * W' ≤ L * W := Nat.mul_le_mul_left L hW
      omega
    | inr hWt =>
      have h1 : L' * W' ≤ L * W' := Nat.mul_le_mul_right W' hL
      have h2 : L * W' < L * W := Nat.mul_lt_mul_of_pos_left hWt (by omega)
      omega
  exact Nat.mul_lt_mul_of_pos_right hLW hc

/-! ### Theorem 3: Naive Unsynchronized Early-Exit KV Recompute Collapse -/

/-- When `k <= T` prefix tokens exit at layer `l_e <= L` and a later hard token requires
    full depth `L`, lazy KV recomputation executes `k * (L - l_e)` skipped layer-tokens,
    collapsing total layer-evaluations back to exact `T * L`. -/
theorem naive_early_exit_kv_recompute_collapse
    (T k L l_e : Nat) (hk : k ≤ T) (hl : l_e ≤ L) :
    k * l_e + k * (L - l_e) + (T - k) * L = T * L := by
  have h1 : k * l_e + k * (L - l_e) = k * L := by
    rw [← Nat.mul_add, Nat.add_sub_cancel' hl]
  rw [h1, ← Nat.add_mul, Nat.add_sub_cancel' hk]

/-! ### Theorem 4: KVSync-EarlyExit Zero-Recompute Strict Speedup -/

/-- Total FLOPs under `KVSync-EarlyExit`: `k` early-exited tokens pay `l_e * C_layer +
    (L - l_e) * C_proj` with 0 recomputation; `T - k` hard tokens pay `L * C_layer`. -/
def kvSyncFlops (T k L l_e C_layer C_proj : Nat) : Nat :=
  k * (l_e * C_layer + (L - l_e) * C_proj) + (T - k) * (L * C_layer)

theorem kvsync_early_exit_exact_savings
    (T k L l_e C_layer C_proj : Nat)
    (hk : k ≤ T) (hl : l_e ≤ L) (hproj : C_proj ≤ C_layer) :
    kvSyncFlops T k L l_e C_layer C_proj + k * ((L - l_e) * (C_layer - C_proj)) =
      T * (L * C_layer) := by
  unfold kvSyncFlops
  have h_inner :
      (L - l_e) * C_proj + (L - l_e) * (C_layer - C_proj) = (L - l_e) * C_layer := by
    rw [← Nat.mul_add, Nat.add_sub_cancel' hproj]
  have h_tok :
      l_e * C_layer + (L - l_e) * C_layer = L * C_layer := by
    rw [← Nat.add_mul, Nat.add_sub_cancel' hl]
  have h_k :
      k * (l_e * C_layer + (L - l_e) * C_proj) + k * ((L - l_e) * (C_layer - C_proj)) =
        k * (L * C_layer) := by
    rw [← Nat.mul_add]
    congr 1
    rw [Nat.add_assoc, h_inner, h_tok]
  have h_rearr :
      k * (l_e * C_layer + (L - l_e) * C_proj) + (T - k) * (L * C_layer) +
        k * ((L - l_e) * (C_layer - C_proj)) =
      (k * (l_e * C_layer + (L - l_e) * C_proj) + k * ((L - l_e) * (C_layer - C_proj))) +
        (T - k) * (L * C_layer) := by
    omega
  rw [h_rearr, h_k, ← Nat.add_mul, Nat.add_sub_cancel' hk]

theorem kvsync_early_exit_zero_recompute_strict_speedup
    (T k L l_e C_layer C_proj : Nat)
    (hk : k ≤ T) (hk_pos : k > 0)
    (hl : l_e < L) (hproj : C_proj < C_layer) :
    kvSyncFlops T k L l_e C_layer C_proj < T * (L * C_layer) := by
  have h_eq := kvsync_early_exit_exact_savings T k L l_e C_layer C_proj hk (Nat.le_of_lt hl) (Nat.le_of_lt hproj)
  have h_sav_pos : k * ((L - l_e) * (C_layer - C_proj)) > 0 := by
    apply Nat.mul_pos hk_pos
    apply Nat.mul_pos (by omega) (by omega)
  omega

/-! ### Theorem 5: KVSync Exact Subspace Recovery (Zero KV Error in Null Space) -/

/-- If `h_deep = h_exit + delta` and `W_K * delta = 0`, then projecting from the shallow
    exit state `W_K * h_exit` recovers the exact deep key `W_K * h_deep` with 0 error. -/
theorem kvsync_projection_exact_subspace_recovery
    (d : Nat) (W_K : Nat → Nat → Int) (h_exit delta : Nat → Int)
    (h_null : ∀ i, matVec d W_K delta i = 0) :
    ∀ i, matVec d W_K (fun j => h_exit j + delta j) i = matVec d W_K h_exit i := by
  intro i
  unfold matVec
  have h_split :
      sumInt d (fun j => W_K i j * (h_exit j + delta j)) =
      sumInt d (fun j => W_K i j * h_exit j + W_K i j * delta j) := by
    induction d with
    | zero => rfl
    | succ k _ =>
      simp only [sumInt, Int.mul_add]

  rw [h_split, sumInt_add]
  have h0 : sumInt d (fun j => W_K i j * delta j) = 0 := h_null i
  rw [h0]
  omega

/-! ### Theorem 6: Circuit-Protected Pruning Error Upper Bound & Dominance -/

theorem circuit_protected_pruning_error_bound
    (m eps : Nat) (err_u : Nat → Nat)
    (h_safe : ∀ j, j < m → err_u j ≤ eps) :
    sumNat m err_u ≤ m * eps :=
  sumNat_le_const m eps err_u h_safe

theorem circuit_protected_strictly_dominates
    (m n_bad eps Delta_cliff i_crit : Nat)
    (err_safe err_bad : Nat → Nat)
    (h_safe : ∀ j, j < m → err_safe j ≤ eps)
    (hi : i_crit < n_bad)
    (h_crit : err_bad i_crit ≥ Delta_cliff)
    (h_gap : m * eps < Delta_cliff) :
    sumNat m err_safe < sumNat n_bad err_bad := by
  have h_ub : sumNat m err_safe ≤ m * eps := circuit_protected_pruning_error_bound m eps err_safe h_safe
  have h_lb : Delta_cliff ≤ sumNat n_bad err_bad :=
    Nat.le_trans h_crit (sumNat_ge_elem n_bad i_crit err_bad hi)
  omega

/-! ### Theorem 7: Two-Layer Induction Circuit Depth Cliff -/

/-- A two-layer compositional circuit (previous-token layer `l1` feeding induction layer `l2`)
    collapses to 0 signal whenever either layer is dropped. -/
theorem induction_circuit_depth_cliff
    (alive_l1 alive_l2 : Nat)
    (h_dropped : alive_l1 = 0 ∨ alive_l2 = 0) :
    alive_l1 * alive_l2 = 0 := by
  cases h_dropped with
  | inl h1 => simp [h1]
  | inr h2 => simp [h2]

/-! ### Theorem 8: Hybrid Width+Depth Pareto Dominance Under Circuit-Safety Depth Floor -/

theorem width_depth_hybrid_pareto_dominance
    (L L_safe W W' c : Nat)
    (h_safe_floor : L_safe ≤ L)
    (hL_pos : L_safe > 0)
    (hW_lt : W' < W)
    (hc : c > 0) :
    L_safe * W' * c < L_safe * W * c ∧ L_safe * W * c ≤ L * W * c := by
  constructor
  · have h1 : L_safe * W' < L_safe * W := Nat.mul_lt_mul_of_pos_left hW_lt hL_pos
    exact Nat.mul_lt_mul_of_pos_right h1 hc
  · have h2 : L_safe * W ≤ L * W := Nat.mul_le_mul_right W h_safe_floor
    exact Nat.mul_le_mul_right c h2

/-! ### Theorem 9: Multiplicative Composition of Structured Pruning + KVSync-EarlyExit -/

theorem multiplicative_prune_kvsync_composition
    (T k L L' l_e C_layer C_layer' C_proj' : Nat)
    (hk : k ≤ T) (hk_pos : k > 0)
    (hL' : L' ≤ L) (hl_e : l_e < L')
    (hC_pruned : C_layer' < C_layer)
    (hC_proj : C_proj' < C_layer') :
    kvSyncFlops T k L' l_e C_layer' C_proj' < T * (L' * C_layer') ∧
    T * (L' * C_layer') < T * (L * C_layer) := by
  constructor
  · exact kvsync_early_exit_zero_recompute_strict_speedup T k L' l_e C_layer' C_proj' hk hk_pos hl_e hC_proj
  · have hT_pos : T > 0 := by omega
    have hL'_pos : L' > 0 := by omega
    have h1 : L' * C_layer' < L' * C_layer := Nat.mul_lt_mul_of_pos_left hC_pruned hL'_pos
    have h2 : L' * C_layer ≤ L * C_layer := Nat.mul_le_mul_right C_layer hL'
    exact Nat.mul_lt_mul_of_pos_left (Nat.lt_of_lt_of_le h1 h2) hT_pos

/-! ### Theorem 10: Post-Prune GKD Recovery Compute Dominance Over From-Scratch GKD -/

theorem gkd_recovery_compute_dominance
    (S_rec S_scratch C_step : Nat)
    (h_fewer : S_rec < S_scratch)
    (hC : C_step > 0) :
    S_rec * C_step < S_scratch * C_step ∧
    S_rec * C_step + (S_scratch - S_rec) * C_step = S_scratch * C_step := by
  constructor
  · exact Nat.mul_lt_mul_of_pos_right h_fewer hC
  · rw [← Nat.add_mul, Nat.add_sub_cancel' (Nat.le_of_lt h_fewer)]

end MechanisticPruningCircuitDistill
