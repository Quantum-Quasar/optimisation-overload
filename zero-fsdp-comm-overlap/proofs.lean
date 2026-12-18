/-
Machine-checked Lean 4 core proofs for `zero-fsdp-comm-overlap/`.
Uses pure Lean 4.36.0 core (`Init`) only: zero external dependencies, zero `sorry`, zero custom axioms.

Theorems proved:
  1. `zero_memory_strict_hierarchy`:
     For any positive parameter count P > 0 and cluster size N > 1, the exact per-GPU
     model-state memory (scaled by N to avoid integer division truncation) satisfies
     the strict hierarchy:
       ZeRO-3 (16*P) < ZeRO-2 (2*P*N + 14*P) < ZeRO-1 (4*P*N + 12*P) < DDP (16*P*N).
  2. `hsdp_internode_volume_reduction` & `hsdp_internode_beats_single_zero3_collective`:
     Across M >= 2 nodes of G >= 2 GPUs each (N = G * M), HSDP inter-node AllReduce
     volume on the (V / G) shard strictly improves over global ZeRO-3 inter-node volume
     (scaled by G * M):
       2 * (M - 1) * V < 3 * (G * M - 1) * V.
     For G >= 3 (including all 8-GPU NVLink nodes), HSDP inter-node volume is strictly
     smaller than even a single global ZeRO-3 collective:
       2 * (M - 1) * V < (G * M - 1) * V.
  3. `alpha_beta_bucket_amgm_lower_bound` & `alpha_beta_bucket_amgm_equality`:
     For the comm-bound alpha-beta bucket latency objective E(B) = gamma * B + (alpha * M) / B,
     clearing denominator B > 0 gives the exact AM-GM lower bound:
       4 * (gamma * B * B) * (alpha * M) <= (gamma * B * B + alpha * M) ^ 2,
     with exact equality attained when gamma * B * B = alpha * M (B* = sqrt(alpha * M / gamma)).
  4. `overlap_hiding_sufficiency`:
     In the 2-stage compute/comm pipeline with K >= 2 buckets, whenever per-bucket comm
     time t_m satisfies 0 < t_m <= t_c (per-bucket compute time):
       (a) The compute-bound branch dominates the comm-bound branch: t_c + K * t_m <= K * t_c + t_m.
       (b) Pipelined execution is strictly faster than unoverlapped execution:
           K * t_c + t_m < K * t_c + K * t_m.
  5. `hpz_oom_trigger_theorem`:
     If base HBM usage M_base leaves headroom M_cap - M_base < M_hpz, then enabling
     ZeRO++ secondary weight sharding (hpZ) strictly exceeds HBM capacity:
       M_cap < M_base + M_hpz.
-/

namespace ZeroFsdpCommOverlap

/-- Theorem 1 (Exact ZeRO-1 / ZeRO-2 / ZeRO-3 Per-GPU Memory Reduction Hierarchy):
    Multiplying exact per-GPU model-state bytes by N > 1 gives exact integers:
      - ZeRO-3: 16 * P
      - ZeRO-2: 2 * P * N + 14 * P
      - ZeRO-1: 4 * P * N + 12 * P
      - DDP:    16 * P * N
    For every P > 0 and N > 1, these satisfy strict monotonic reduction. -/
theorem zero_memory_strict_hierarchy
    (P N : Nat)
    (hP : 0 < P)
    (hN : 1 < N) :
    16 * P < 2 * P * N + 14 * P ∧
    2 * P * N + 14 * P < 4 * P * N + 12 * P ∧
    4 * P * N + 12 * P < 16 * P * N := by
  have hPN : P < P * N := by
    have h1 : P * 1 < P * N := Nat.mul_lt_mul_of_pos_left hN hP
    simpa [Nat.mul_one] using h1
  simp only [Nat.mul_assoc]
  refine ⟨?_, ?_, ?_⟩
  · omega
  · omega
  · omega

/-- Theorem 2a (HSDP Inter-Node Communication Volume Reduction vs. Global ZeRO-3):
    For M >= 2 nodes with G >= 2 GPUs/node and model byte volume V > 0,
    HSDP inter-node AllReduce volume (2 * (M - 1) / M * (V / G)) is strictly less
    than global ZeRO-3 total inter-node volume (3 * (G * M - 1) / (G * M) * V).
    Cleared of denominators (multiplied by G * M): 2 * (M - 1) * V < 3 * (G * M - 1) * V. -/
theorem hsdp_internode_volume_reduction
    (G M V : Nat)
    (hG : 2 ≤ G)
    (hM : 2 ≤ M)
    (hV : 0 < V) :
    2 * (M - 1) * V < 3 * (G * M - 1) * V := by
  have hGM : 2 * M ≤ G * M := Nat.mul_le_mul_right M hG
  have h_coeff : 2 * (M - 1) < 3 * (G * M - 1) := by omega
  exact Nat.mul_lt_mul_of_pos_right h_coeff hV

/-- Theorem 2b (Stronger HSDP Inter-Node Bound for G >= 3, e.g. 8-GPU NVLink Nodes):
    When G >= 3 and M >= 2, HSDP inter-node AllReduce volume is strictly smaller than
    even a single global ZeRO-3 collective: 2 * (M - 1) * V < (G * M - 1) * V. -/
theorem hsdp_internode_beats_single_zero3_collective
    (G M V : Nat)
    (hG : 3 ≤ G)
    (hM : 2 ≤ M)
    (hV : 0 < V) :
    2 * (M - 1) * V < (G * M - 1) * V := by
  have hGM : 3 * M ≤ G * M := Nat.mul_le_mul_right M hG
  have h_coeff : 2 * (M - 1) < G * M - 1 := by omega
  exact Nat.mul_lt_mul_of_pos_right h_coeff hV

/-- Helper Theorem (Non-negativity of integer squares in pure Lean 4 core). -/
theorem int_sq_nonneg (d : Int) : 0 ≤ d * d := by
  cases Int.le_total 0 d with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hn : 0 ≤ -d := by omega
    have hmul : 0 ≤ (-d) * (-d) := Int.mul_nonneg hn hn
    simpa [Int.neg_mul_neg] using hmul

/-- Helper Theorem (Algebraic AM-GM in Int):
    For any integers a, b, 4 * a * b <= (a + b) * (a + b). -/
theorem four_mul_le_add_sq (a b : Int) : 4 * a * b ≤ (a + b) * (a + b) := by
  have hsq : 0 ≤ (a - b) * (a - b) := int_sq_nonneg (a - b)
  have h_add : (a + b) * (a + b) = a * a + a * b + (b * a + b * b) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have h_sub : (a - b) * (a - b) = a * a - a * b - (b * a - b * b) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have h_comm : b * a = a * b := Int.mul_comm b a
  have h_assoc : 4 * a * b = 4 * (a * b) := Int.mul_assoc 4 a b
  rw [h_add, h_comm, h_assoc]
  rw [h_sub, h_comm] at hsq
  omega

/-- Theorem 3a (OptBucket-FSDP Alpha-Beta AM-GM Lower Bound):
    For any positive bucket size B, compute rate gamma, startup latency alpha, and
    model volume M, the exposed comm-bound overhead E(B) = gamma * B + alpha * M / B
    satisfies the exact cleared-denominator lower bound:
      4 * (gamma * B * B) * (alpha * M) <= (gamma * B * B + alpha * M) ^ 2. -/
theorem alpha_beta_bucket_amgm_lower_bound
    (gamma alpha M B : Int) :
    4 * (gamma * B * B) * (alpha * M) ≤
    (gamma * B * B + alpha * M) * (gamma * B * B + alpha * M) := by
  exact four_mul_le_add_sq (gamma * B * B) (alpha * M)

/-- Theorem 3b (OptBucket-FSDP Exact Attainment at B*):
    Equality in the AM-GM lower bound holds exactly when gamma * B * B = alpha * M
    (equivalently, B* = sqrt(alpha * M / gamma)). -/
theorem alpha_beta_bucket_amgm_equality
    (gamma alpha M B : Int)
    (h_opt : gamma * B * B = alpha * M) :
    4 * (gamma * B * B) * (alpha * M) =
    (gamma * B * B + alpha * M) * (gamma * B * B + alpha * M) := by
  rw [h_opt]
  have h_add :
      (alpha * M + alpha * M) * (alpha * M + alpha * M) =
      (alpha * M) * (alpha * M) + (alpha * M) * (alpha * M) +
      ((alpha * M) * (alpha * M) + (alpha * M) * (alpha * M)) := by
    rw [Int.add_mul, Int.mul_add]
  have h_assoc : 4 * (alpha * M) * (alpha * M) = 4 * ((alpha * M) * (alpha * M)) :=
    Int.mul_assoc 4 (alpha * M) (alpha * M)
  rw [h_add, h_assoc]
  omega

/-- Theorem 4 (Backward-Pass Pipeline Overlap Hiding Sufficiency):
    For K >= 2 buckets, if per-bucket comm time t_m satisfies 0 < t_m <= t_c:
      (1) The compute-bound branch dominates the comm-bound branch: t_c + K * t_m <= K * t_c + t_m.
      (2) Pipelined execution is strictly faster than unoverlapped execution:
          K * t_c + t_m < K * t_c + K * t_m. -/
theorem overlap_hiding_sufficiency
    (K t_c t_m : Nat)
    (hK : 2 ≤ K)
    (htm_pos : 0 < t_m)
    (h_hide : t_m ≤ t_c) :
    t_c + K * t_m ≤ K * t_c + t_m ∧ K * t_c + t_m < K * t_c + K * t_m := by
  have h_mul_le : (K - 1) * t_m ≤ (K - 1) * t_c := Nat.mul_le_mul_left (K - 1) h_hide
  have h_tm_lt : 1 * t_m < K * t_m := Nat.mul_lt_mul_of_pos_right (by omega) htm_pos
  have h_split_m : (K - 1) * t_m + t_m = K * t_m := by
    have h := Nat.add_mul (K - 1) 1 t_m
    rw [Nat.sub_add_cancel (by omega), Nat.one_mul] at h
    exact h.symm
  have h_split_c : (K - 1) * t_c + t_c = K * t_c := by
    have h := Nat.add_mul (K - 1) 1 t_c
    rw [Nat.sub_add_cancel (by omega), Nat.one_mul] at h
    exact h.symm
  refine ⟨?_, ?_⟩
  · omega
  · simp only [Nat.one_mul] at h_tm_lt
    omega

/-- Theorem 5 (ZeRO++ hpZ Tight-HBM OOM Trigger):
    If base memory M_base <= M_cap leaves headroom (M_cap - M_base) strictly smaller
    than the secondary weight partition M_hpz, then enabling hpZ strictly overflows HBM:
      M_cap < M_base + M_hpz. -/
theorem hpz_oom_trigger_theorem
    (M_base M_cap M_hpz : Nat)
    (h_base_fits : M_base ≤ M_cap)
    (h_tight : M_cap - M_base < M_hpz) :
    M_cap < M_base + M_hpz := by
  omega

end ZeroFsdpCommOverlap
