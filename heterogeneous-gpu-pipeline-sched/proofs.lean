/-
  proofs.lean — Machine-Checked Lean 4 Core Proofs for `heterogeneous-gpu-pipeline-sched/`.
  Pure Lean 4 core (`Init` only — ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s).

  Formalizes and machine-checks 10 core theorems for Heterogeneous GPU Pipeline Parallelism
  (`HetPipe-DP`):
    1. `stage_le_bottleneck`:
       Every stage latency in a pipeline is bounded above by the bottleneck (`maxList`).
    2. `steady_state_step_eq_bottleneck`:
       Adding one microbatch in steady state increases pipeline makespan by exactly
       the maximum stage latency (`bottleneck`).
    3. `pipeline_makespan_ge_bottleneck`:
       For any pipeline with `M >= 1` microbatches, makespan is at least `M * bottleneck`.
    4. `uniform_pipeline_makespan`:
       For `P` uniform stages of latency `T` and `M >= 1` microbatches, total makespan
       equals `(M + P - 1) * T`.
    5. `bubble_fraction_exact_identity`:
       Exact cleared-denominator proof of the pipeline bubble fraction formula
       `BubbleFraction(P, M) = (P - 1) / (M + P - 1)`:
       `bubble_time * (M + P - 1) = (P - 1) * total_stage_time`.
    6. `bubble_fraction_monotone_in_M`:
       Increasing the number of microbatches `M1 <= M2` monotonically reduces the
       bubble fraction `(P - 1) / (M + P - 1)` (in exact cleared-denominator form).
    7. `layer_conservation_partition` & `layer_conservation_cons`:
       Exact layer conservation across prefix/suffix splits and recursive DP partitions.
    8. `balanced_dominates_uniform_makespan`:
       Strict throughput / makespan dominance of balanced heterogeneous partitioning
       over uniform partitioning across ALL `M >= 1` microbatches whenever a fast tier
       (`t_fast < t_slow`) absorbs `d` layers (`0 < d <= k`) without exceeding the
       slow tier's uniform bottleneck `k * t_slow`.
    9. `hbm_activation_asymmetry`:
       In 1F1B pipeline schedules with `P` stages and `M >= P` microbatches, earlier
       stage `s1 < s2 < P` holds strictly more in-flight activations (`P - s2 < P - s1`),
       justifying descending-HBM tier placement (`B200 -> H100 -> A100`).
-/

namespace HetPipeDP

/-- Sum of stage latencies (or layer counts) in a list. -/
def sumList : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumList xs

/-- Maximum stage latency (bottleneck) of a pipeline. -/
def maxList : List Nat → Nat
  | [] => 0
  | x :: xs => Nat.max x (maxList xs)

/-- Analytical 1F1B pipeline makespan for stage latencies `ts` and `M >= 1` microbatches:
    `sumList ts + (M - 1) * maxList ts`. -/
def makespan (ts : List Nat) (M : Nat) : Nat :=
  sumList ts + (M - 1) * maxList ts

-- ============================================================================
-- Theorems 1–3: Pipeline Steady-State Bottleneck = Max Stage Latency
-- ============================================================================

/-- Theorem 1: Every stage latency `t` in `ts` satisfies `t <= maxList ts`. -/
theorem stage_le_bottleneck (t : Nat) : ∀ (ts : List Nat), t ∈ ts → t ≤ maxList ts
  | [], h => nomatch h
  | x :: xs, h => by
    simp only [maxList]
    cases h with
    | head => exact Nat.le_max_left t (maxList xs)
    | tail _ hmem =>
      exact Nat.le_trans (stage_le_bottleneck t xs hmem) (Nat.le_max_right x (maxList xs))

/-- Theorem 2 (Steady-State Marginal Cost = Bottleneck Stage Latency):
    Adding one microbatch (`M -> M + 1`, with `M >= 1`) increases total pipeline
    makespan by exactly `maxList ts`. -/
theorem steady_state_step_eq_bottleneck (ts : List Nat) (M : Nat) (hM : 1 ≤ M) :
    makespan ts (M + 1) = makespan ts M + maxList ts := by
  unfold makespan
  have hsub : M + 1 - 1 = (M - 1) + 1 := by omega
  rw [hsub, Nat.add_mul, Nat.one_mul, Nat.add_assoc]

/-- Helper: `maxList ts <= sumList ts` for any list of natural numbers. -/
theorem maxList_le_sumList : ∀ (ts : List Nat), maxList ts ≤ sumList ts
  | [] => Nat.le_refl 0
  | x :: xs => by
    simp only [maxList, sumList]
    have ih := maxList_le_sumList xs
    exact Nat.max_le.mpr ⟨Nat.le_add_right x (sumList xs), Nat.le_trans ih (Nat.le_add_left (sumList xs) x)⟩

/-- Theorem 3 (Pipeline Makespan Lower Bound by Bottleneck):
    For any pipeline `ts` and `M >= 1` microbatches, total makespan is at least
    `M * maxList ts`. -/
theorem pipeline_makespan_ge_bottleneck (ts : List Nat) (M : Nat) (hM : 1 ≤ M) :
    M * maxList ts ≤ makespan ts M := by
  unfold makespan
  have hms : maxList ts ≤ sumList ts := maxList_le_sumList ts
  have hdecomp : M * maxList ts = maxList ts + (M - 1) * maxList ts := by
    have h1 : M = 1 + (M - 1) := by omega
    conv => lhs; rw [h1]
    rw [Nat.add_mul, Nat.one_mul]
  rw [hdecomp]
  exact Nat.add_le_add_right hms ((M - 1) * maxList ts)

-- ============================================================================
-- Theorems 4–6: Uniform Makespan & Exact Bubble Fraction (P - 1) / (M + P - 1)
-- ============================================================================

/-- Helper: `sumList (List.replicate P T) = P * T`. -/
theorem sumList_replicate (P T : Nat) : sumList (List.replicate P T) = P * T := by
  induction P with
  | zero => simp [List.replicate, sumList]
  | succ n ih =>
    rw [List.replicate_succ, sumList, ih, Nat.succ_mul, Nat.add_comm]

/-- Helper: `maxList (List.replicate P T) = T` whenever `P >= 1`. -/
theorem maxList_replicate (P T : Nat) (hP : 1 ≤ P) : maxList (List.replicate P T) = T := by
  induction P with
  | zero => omega
  | succ n ih =>
    cases n with
    | zero =>
      rw [List.replicate_succ, List.replicate_zero, maxList, maxList]
      exact Nat.max_eq_left (Nat.zero_le T)
    | succ m =>
      have h1 : 1 ≤ m + 1 := by omega
      rw [List.replicate_succ, maxList, ih h1]
      exact Nat.max_eq_left (Nat.le_refl T)

/-- Theorem 4 (Uniform Pipeline Makespan):
    For `P >= 1` uniform stages of latency `T` and `M >= 1` microbatches,
    `makespan (List.replicate P T) M = (M + P - 1) * T`. -/
theorem uniform_pipeline_makespan (P M T : Nat) (hP : 1 ≤ P) (hM : 1 ≤ M) :
    makespan (List.replicate P T) M = (M + P - 1) * T := by
  unfold makespan
  rw [sumList_replicate, maxList_replicate P T hP]
  have h1 : P + (M - 1) = M + P - 1 := by omega
  rw [← Nat.add_mul, h1]

/-- Theorem 5 (Exact Bubble Fraction Identity):
    For `P >= 1` uniform stages of latency `T` and `M >= 1` microbatches:
      `total_stage_time = P * ((M + P - 1) * T)`
      `useful_time      = P * (M * T)`
      `bubble_time      = total_stage_time - useful_time`
    Then in exact cleared-denominator form:
      `bubble_time * (M + P - 1) = (P - 1) * total_stage_time`,
    i.e., `bubble_time / total_stage_time = (P - 1) / (M + P - 1)`. -/
theorem bubble_fraction_exact_identity (P M T : Nat) (hP : 1 ≤ P) (hM : 1 ≤ M) :
    (P * ((M + P - 1) * T) - P * (M * T)) * (M + P - 1) =
    (P - 1) * (P * ((M + P - 1) * T)) := by
  have hdiff : P * ((M + P - 1) * T) - P * (M * T) = P * ((P - 1) * T) := by
    have hsplit : M + P - 1 = M + (P - 1) := by omega
    rw [hsplit, Nat.add_mul, Nat.mul_add]
    exact Nat.add_sub_cancel_left (P * (M * T)) (P * ((P - 1) * T))
  rw [hdiff]
  ac_rfl

/-- Theorem 6 (Bubble Fraction Monotonicity in Microbatch Count `M`):
    Increasing `M1 <= M2` monotonically decreases `(P - 1) / (M + P - 1)`,
    proved in exact cleared-denominator form:
      `(P - 1) * (M1 + P - 1) <= (P - 1) * (M2 + P - 1)`. -/
theorem bubble_fraction_monotone_in_M (P M1 M2 : Nat) (hP : 1 ≤ P) (hM : M1 ≤ M2) :
    (P - 1) * (M1 + P - 1) ≤ (P - 1) * (M2 + P - 1) := by
  have h1 : M1 + P - 1 ≤ M2 + P - 1 := by omega
  exact Nat.mul_le_mul_left (P - 1) h1

-- ============================================================================
-- Theorem 7: Total Layer Conservation Across DP Partitions
-- ============================================================================

/-- Theorem 7a: Splitting `L` layers into `k` prefix layers and `L - k` suffix layers
    (`k <= L`) conserves total layer count `L`. -/
theorem layer_conservation_partition (L k : Nat) (hk : k ≤ L) :
    k + (L - k) = L := by
  omega

/-- Theorem 7b: Inductive layer conservation for recursive DP stage assignment:
    if stage 0 takes `l <= L` layers and the remaining stages conserve `L - l`,
    then `sumList (l :: rest) = L`. -/
theorem layer_conservation_cons (L l : Nat) (rest : List Nat)
    (hl : l ≤ L) (hrest : sumList rest = L - l) :
    sumList (l :: rest) = L := by
  simp only [sumList, hrest]
  omega

-- ============================================================================
-- Theorem 8: Strict Throughput Dominance of Balanced Heterogeneous Partitioning
-- ============================================================================

/-- Theorem 8 (Strict Throughput Dominance over Uniform Partitioning):
    Consider a 2-tier heterogeneous pipeline with a fast GPU (`t_fast` per layer)
    and a slow GPU (`t_slow` per layer, `t_fast < t_slow`), splitting `2 * k` layers.
    - Uniform partitioning assigns `(k, k)` layers:
        `makespan_uniform = makespan [k * t_fast, k * t_slow] M`.
    - Balanced heterogeneous partitioning shifts `d` layers (`0 < d <= k`) from the
      slow GPU to the fast GPU, assigning `(k + d, k - d)` layers, with
      `(k + d) * t_fast < k * t_slow`.
    Then for EVERY `M >= 1` microbatches, balanced heterogeneous partitioning
    achieves STRICTLY LOWER makespan (strictly higher throughput) than uniform
    partitioning, while conserving total layers `(k + d) + (k - d) = 2 * k`. -/
theorem balanced_dominates_uniform_makespan
    (k d t_fast t_slow M : Nat)
    (_hM : 1 ≤ M)
    (hd_pos : 0 < d)
    (hd_le : d ≤ k)
    (ht_lt : t_fast < t_slow)
    (hbal : (k + d) * t_fast < k * t_slow) :
    makespan [(k + d) * t_fast, (k - d) * t_slow] M <
    makespan [k * t_fast, k * t_slow] M := by
  simp only [makespan, sumList, maxList, Nat.add_zero]
  have hmax_zero : ∀ a : Nat, Nat.max a 0 = a := by
    intro a; simp only [Nat.max_def]; split <;> omega
  rw [hmax_zero ((k - d) * t_slow), hmax_zero (k * t_slow)]
  -- 1. Uniform bottleneck is `k * t_slow` because `t_fast < t_slow`
  have hunif_le : k * t_fast ≤ k * t_slow :=
    Nat.mul_le_mul_left k (Nat.le_of_lt ht_lt)
  have hunif_max : Nat.max (k * t_fast) (k * t_slow) = k * t_slow := by
    simp only [Nat.max_def]; split <;> omega
  rw [hunif_max]
  -- 2. Balanced bottleneck is strictly less than `k * t_slow`
  have hslow_dec : (k - d) * t_slow < k * t_slow := by
    have ht_pos : 0 < t_slow := by omega
    have hkd : k - d < k := by omega
    exact Nat.mul_lt_mul_of_pos_right hkd ht_pos
  have hbal_max_lt : Nat.max ((k + d) * t_fast) ((k - d) * t_slow) < k * t_slow :=
    Nat.max_lt.mpr ⟨hbal, hslow_dec⟩
  -- 3. Sum of stage latencies also strictly decreases:
  --    (k + d) * t_fast + (k - d) * t_slow < k * t_fast + k * t_slow
  have hsum_lt :
      (k + d) * t_fast + (k - d) * t_slow < k * t_fast + k * t_slow := by
    have hfast_exp : (k + d) * t_fast = k * t_fast + d * t_fast := Nat.add_mul k d t_fast
    have hslow_exp : k * t_slow = (k - d) * t_slow + d * t_slow := by
      have hkd_eq : k = (k - d) + d := by omega
      conv => lhs; rw [hkd_eq]
      exact Nat.add_mul (k - d) d t_slow
    have hd_lt : d * t_fast < d * t_slow := Nat.mul_lt_mul_of_pos_left ht_lt hd_pos
    rw [hfast_exp, hslow_exp]
    omega
  -- 4. Combine sum inequality + (M - 1) * max inequality
  have hterm_le :
      (M - 1) * Nat.max ((k + d) * t_fast) ((k - d) * t_slow) ≤ (M - 1) * (k * t_slow) :=
    Nat.mul_le_mul_left (M - 1) (Nat.le_of_lt hbal_max_lt)
  omega

-- ============================================================================
-- Theorem 9: 1F1B HBM Activation Asymmetry (Early Stages Hold More Activations)
-- ============================================================================

/-- Theorem 9 (1F1B In-Flight Activation Asymmetry):
    In 1F1B pipeline parallelism with `P` stages and `M >= P` microbatches,
    stage `s` holds `min(M, P - s) = P - s` in-flight microbatches.
    Therefore, any earlier stage `s1 < s2 < P` holds strictly more in-flight
    activations than `s2`, proving that placing smaller-HBM tiers in early stages
    strictly increases their peak activation footprint. -/
theorem hbm_activation_asymmetry (P M s1 s2 : Nat)
    (hM : P ≤ M) (hs12 : s1 < s2) (hs2 : s2 < P) :
    Nat.min M (P - s2) < Nat.min M (P - s1) := by
  have h1 : P - s2 ≤ M := by omega
  have h2 : P - s1 ≤ M := by omega
  simp only [Nat.min_def]
  split <;> split <;> omega

end HetPipeDP
