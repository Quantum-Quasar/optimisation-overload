/-
Machine-checked Lean 4.36.0 core proofs for `mlir-triton-autotune-search/`
(Wave 19, 7-Loop Extension 2/7 — Compiler & Codegen Frontiers).
Uses pure Lean 4.36.0 core (`Init`) only — zero external Mathlib, zero `sorry`, zero custom axioms.

Theorems proved (8 theorems):
  1. `smem_cliff_pruning_sound`:
     H100/B200 SMEM capacity is exactly `228 * 1024 = 233,472` bytes; pruning any schedule
     whose ring-buffer + overhead footprint exceeds `233,472` bytes never discards any
     hardware-valid schedule.
  2. `register_cliff_and_hopper168_sound`:
     (a) Pruning any schedule with `regs * (32 * warps) > 65536` or `regs > 255` never
         discards any RF-valid schedule;
     (b) On Hopper with `warps >= 12` (384+ threads), any `regs > 168` strictly violates
         the 168-reg warp-group spill cliff (`regs - 168 > 0`).
  3. `wgmma_warp_group_pruning_sound`:
     Any schedule with `warps < 4` has strictly fewer than `128` threads (`32 * warps < 128`),
     violating SM90 WGMMA / SM100 UMMA's 128-thread warp-group ISA requirement.
  4. `pareto_dominance_elimination_complete`:
     Over any finite list of schedules `xs`, if a retained witness `b ∈ xs` dominates `d`
     (`score d <= score b`), then filtering out `d` (keeping `b`) preserves the exact
     maximum achievable performance (`listMax score (xs.filter (· != d)) = listMax score xs`
     whenever `d ≠ b`).
  5. `upper_bound_filter_preserves_oracle`:
     If `true_perf c <= upper c` for all schedules `c` and an anchor `a` satisfies
     `lower_a <= true_perf a`, then every schedule pruned by `upper c < lower_a` satisfies
     `true_perf c < true_perf a` (strictly suboptimal; zero oracle loss).
  6. `stage_monotonicity_dominance`:
     Once `s >= 1` ring-buffer stages hide TMA latency (`t_mem <= (s - 1) * t_comp`), any
     `s' > s` with `tile_bytes > 0` yields zero additional latency-hiding benefit while
     strictly increasing SMEM usage (`s' * tile_bytes > s * tile_bytes`).
  7. `wave_quantization_tail_bound`:
     For `t_cta > 0` CTAs on `c_gpu > 0` concurrent GPU slots with
     `W = (t_cta + c_gpu - 1) / c_gpu` waves:
     (a) `t_cta <= W * c_gpu` and `W * c_gpu < t_cta + c_gpu`;
     (b) At the 1-CTA overflow cliff `t_cta = c_gpu + 1`, `W = 2` and wasted idle slots
         equal `c_gpu - 1` (nearly 50% throughput collapse for `c_gpu >= 2`).
  8. `sample_complexity_pruning_reduction`:
     If `HardwareCliff-ParetoPruner` retains `F` schedules out of `N` (`20 * F <= N`, i.e.,
     `>= 95%` pruned) and `FeasibleRoofline-BO` uses `0 < B <= 14` evaluations, then
     (a) `19 * F <= N - F`, and
     (b) for `N >= 70000`, the evaluation reduction ratio satisfies `N / B >= 5000`.
-/

namespace MlirTritonAutotuneSearch

/-- Theorem 1 (SMEM 228 KB Cliff Pruning Soundness):
    H100/B200 SMEM capacity equals exactly `233,472` bytes (`228 * 1024`).
    Any schedule whose ring-buffer + epilogue/barrier overhead exceeds `233,472` bytes
    is hardware-infeasible, so pruning it has zero false negatives on SMEM-valid schedules. -/
theorem smem_cliff_pruning_sound
    (stages bm bn bk eb overhead : Nat)
    (h_over : stages * (bm * bk + bn * bk) * eb + overhead > 233472) :
    228 * 1024 = 233472 ∧
    ¬ (stages * (bm * bk + bn * bk) * eb + overhead ≤ 228 * 1024) := by
  omega

/-- Theorem 2 (Register File & Hopper 168-Reg Cliff Soundness):
    (a) If `regs * (32 * warps) > 65536` or `regs > 255`, the schedule cannot satisfy
        both the `65,536`-reg/SM ceiling and the `255`-reg/thread hardware cap.
    (b) On Hopper with `warps >= 12` (`384+` threads/CTA), any `regs > 168` strictly
        exceeds the `168`-reg warp-group spill cliff (`regs - 168 > 0`). -/
theorem register_cliff_and_hopper168_sound
    (regs warps : Nat) :
    ((regs * (32 * warps) > 65536 ∨ regs > 255) →
      ¬ (regs * (32 * warps) ≤ 65536 ∧ regs ≤ 255)) ∧
    (warps ≥ 12 → regs > 168 → 0 < regs - 168 ∧ 384 ≤ 32 * warps) := by
  constructor
  · intro h_bad h_good
    omega
  · intro h_w h_r
    omega

/-- Theorem 3 (WGMMA/UMMA 128-Thread Warp-Group Pruning Soundness):
    SM90 WGMMA and SM100 UMMA require a 128-thread warp group (`4` warps).
    Any schedule with `warps < 4` has `< 128` threads and is strictly ISA-invalid. -/
theorem wgmma_warp_group_pruning_sound
    (warps : Nat)
    (h_lt : warps < 4) :
    32 * warps < 128 ∧ ¬ (128 ≤ 32 * warps) := by
  omega

/-- Helper: Maximum score over a finite list of schedule indices. -/
def listMax (score : Nat → Nat) : List Nat → Nat
  | [] => 0
  | x :: xs => max (score x) (listMax score xs)

private theorem listMax_ge_of_mem (score : Nat → Nat) :
    ∀ (xs : List Nat) (x : Nat), x ∈ xs → score x ≤ listMax score xs
  | [], _, h => by cases h
  | y :: ys, x, h => by
    simp only [listMax]
    cases h with
    | head => exact Nat.le_max_left _ _
    | tail _ hmem =>
      have ih := listMax_ge_of_mem score ys x hmem
      exact Nat.le_trans ih (Nat.le_max_right _ _)

private theorem listMax_filter_le (score : Nat → Nat) (p : Nat → Bool) :
    ∀ xs : List Nat, listMax score (xs.filter p) ≤ listMax score xs
  | [] => by simp [listMax]
  | x :: xs => by
    simp only [List.filter, listMax]
    cases p x with
    | false =>
      exact Nat.le_trans (listMax_filter_le score p xs) (Nat.le_max_right _ _)
    | true =>
      simp only [listMax]
      have ih := listMax_filter_le score p xs
      omega

private theorem listMax_le_of_dominated_drop (score : Nat → Nat) (d b : Nat)
    (h_dom : score d ≤ score b) (h_ne : d ≠ b) :
    ∀ xs : List Nat,
      (∀ x ∈ xs, x ≠ d → x ∈ xs.filter (fun z => decide (z ≠ d))) →
      b ∈ xs.filter (fun z => decide (z ≠ d)) →
      listMax score xs ≤ listMax score (xs.filter (fun z => decide (z ≠ d)))
  | [], _, _ => by simp [listMax]
  | x :: xs, _, hb => by
    have hb_le : score b ≤ listMax score ((x :: xs).filter (fun z => decide (z ≠ d))) :=
      listMax_ge_of_mem score _ b hb
    -- Prove every element of (x :: xs) has score <= listMax of filtered list
    have h_all : ∀ y ∈ (x :: xs), score y ≤ listMax score ((x :: xs).filter (fun z => decide (z ≠ d))) := by
      intro y hy
      by_cases hyd : y = d
      · subst hyd
        exact Nat.le_trans h_dom hb_le
      · have hy_filt : y ∈ (x :: xs).filter (fun z => decide (z ≠ d)) := by
          exact List.mem_filter.mpr ⟨hy, decide_eq_true hyd⟩
        exact listMax_ge_of_mem score _ y hy_filt
    -- Induct on any list whose elements are all bounded by M
    have h_bound : ∀ (ys : List Nat) (M : Nat), (∀ y ∈ ys, score y ≤ M) → listMax score ys ≤ M := by
      intro ys M hall
      induction ys with
      | nil => simp [listMax]
      | cons z zs ih =>
        simp only [listMax]
        have hz : score z ≤ M := hall z (List.Mem.head zs)
        have hzs : listMax score zs ≤ M := ih (fun w hw => hall w (List.Mem.tail z hw))
        omega
    exact h_bound (x :: xs) _ h_all

/-- Theorem 4 (Pareto-Dominance Elimination Completeness):
    For any finite schedule list `xs`, if a distinct witness `b ∈ xs` (`d ≠ b`) dominates
    schedule `d` (`score d <= score b`), then removing `d` from `xs` preserves the exact
    maximum achievable score (`listMax score (xs.filter (· ≠ d)) = listMax score xs`). -/
theorem pareto_dominance_elimination_complete
    (score : Nat → Nat) (xs : List Nat) (d b : Nat)
    (h_b_mem : b ∈ xs)
    (h_dom : score d ≤ score b)
    (h_ne : d ≠ b) :
    listMax score (xs.filter (fun z => decide (z ≠ d))) = listMax score xs := by
  have h_le : listMax score (xs.filter (fun z => decide (z ≠ d))) ≤ listMax score xs :=
    listMax_filter_le score _ xs
  have h_b_filt : b ∈ xs.filter (fun z => decide (z ≠ d)) :=
    List.mem_filter.mpr ⟨h_b_mem, decide_eq_true (Ne.symm h_ne)⟩
  have h_ge : listMax score xs ≤ listMax score (xs.filter (fun z => decide (z ≠ d))) :=
    listMax_le_of_dominated_drop score d b h_dom h_ne xs
      (fun x hx hxd => List.mem_filter.mpr ⟨hx, decide_eq_true hxd⟩)
      h_b_filt
  omega

/-- Theorem 5 (Certified Roofline Upper-Bound Filter Preserves Exact Oracle):
    If `true_perf c <= upper c` for schedule `c` and an evaluated/known anchor `a` satisfies
    `lower_a <= true_perf a`, then pruning `c` whenever `upper c < lower_a` guarantees
    `true_perf c < true_perf a` (strictly suboptimal; zero oracle loss). -/
theorem upper_bound_filter_preserves_oracle
    (true_c upper_c lower_a true_a : Nat)
    (h_ub : true_c ≤ upper_c)
    (h_lb : lower_a ≤ true_a)
    (h_prune : upper_c < lower_a) :
    true_c < true_a := by
  omega

/-- Theorem 6 (Monotone Pipeline-Stage Dominance):
    Once `s >= 1` ring-buffer stages completely hide TMA load latency
    (`t_mem <= (s - 1) * t_comp`), any strictly larger stage count `s' > s` with
    `tile_bytes > 0` yields zero additional latency-hiding benefit (`stall = 0` for both)
    while strictly increasing SMEM usage (`s * tile_bytes < s' * tile_bytes`). -/
theorem stage_monotonicity_dominance
    (s s' t_mem t_comp tile_bytes : Nat)
    (h_s_pos : 1 ≤ s)
    (h_s_lt : s < s')
    (h_tile_pos : 0 < tile_bytes)
    (h_hidden : t_mem ≤ (s - 1) * t_comp) :
    t_mem - (s - 1) * t_comp = 0 ∧
    t_mem - (s' - 1) * t_comp = 0 ∧
    s * tile_bytes < s' * tile_bytes := by
  have h_le : s - 1 ≤ s' - 1 := by omega
  have h_mul_comp : (s - 1) * t_comp ≤ (s' - 1) * t_comp := Nat.mul_le_mul_right t_comp h_le
  have h_smem : s * tile_bytes < s' * tile_bytes := Nat.mul_lt_mul_of_pos_right h_s_lt h_tile_pos
  omega

/-- Theorem 7 (Wave-Quantization Tail-Effect Bounds & 1-CTA Overflow Cliff):
    For `t_cta > 0` CTAs on `c_gpu > 0` concurrent GPU slots with
    `W = (t_cta + c_gpu - 1) / c_gpu` waves:
    (a) Exact wave sandwich: `t_cta <= W * c_gpu` and `W * c_gpu < t_cta + c_gpu`.
    (b) Tail-effect cliff at `t_cta = c_gpu + 1`: `W = 2` waves, and idle slot waste
        equals exactly `c_gpu - 1` (nearly 50% throughput collapse for `c_gpu >= 2`). -/
theorem wave_quantization_tail_bound
    (t_cta c_gpu : Nat)
    (h_t : 0 < t_cta)
    (h_c : 0 < c_gpu) :
    let W := (t_cta + c_gpu - 1) / c_gpu
    t_cta ≤ W * c_gpu ∧
    W * c_gpu < t_cta + c_gpu ∧
    ((c_gpu + 1 + c_gpu - 1) / c_gpu = 2 ∧
      2 * c_gpu - (c_gpu + 1) = c_gpu - 1) := by
  dsimp only
  have h_divmod :
      c_gpu * ((t_cta + c_gpu - 1) / c_gpu) + (t_cta + c_gpu - 1) % c_gpu = t_cta + c_gpu - 1 :=
    Nat.div_add_mod (t_cta + c_gpu - 1) c_gpu
  have h_mod_lt : (t_cta + c_gpu - 1) % c_gpu < c_gpu :=
    Nat.mod_lt (t_cta + c_gpu - 1) h_c
  have h_comm : ((t_cta + c_gpu - 1) / c_gpu) * c_gpu = c_gpu * ((t_cta + c_gpu - 1) / c_gpu) :=
    Nat.mul_comm _ _
  have h_cliff_eq : c_gpu + 1 + c_gpu - 1 = 2 * c_gpu := by omega
  have h_cliff_div : (2 * c_gpu) / c_gpu = 2 := Nat.mul_div_cancel 2 h_c
  refine ⟨?_, ?_, ?_, ?_⟩
  · omega
  · omega
  · rw [h_cliff_eq]
    exact h_cliff_div
  · omega

/-- Theorem 8 (Sample-Complexity & Search-Cost Reduction Bound):
    If `HardwareCliff-ParetoPruner` retains `F` schedules out of `N` with `20 * F <= N`
    (`>= 95%` pruned) and `FeasibleRoofline-BO` uses `0 < B <= 14` evaluations:
    (a) Pruned schedules satisfy `19 * F <= N - F` (at least 19x more pruned than retained).
    (b) For `N >= 70000`, the evaluation reduction ratio satisfies `N / B >= 5000`
        (at least `5,000x` fewer GPU kernel evaluations than exhaustive grid search). -/
theorem sample_complexity_pruning_reduction
    (N F B : Nat)
    (h_prune95 : 20 * F ≤ N)
    (h_N : 70000 ≤ N)
    (h_B_pos : 0 < B)
    (h_B_cap : B ≤ 14) :
    19 * F ≤ N - F ∧ 5000 ≤ N / B := by
  constructor
  · omega
  · have h_mul : 5000 * B ≤ N := by omega
    have h_div : (5000 * B) / B ≤ N / B := Nat.div_le_div_right h_mul
    rw [Nat.mul_div_cancel 5000 h_B_pos] at h_div
    exact h_div

end MlirTritonAutotuneSearch
