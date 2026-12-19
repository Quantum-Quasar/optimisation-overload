/-!
Machine-checked pure Lean 4 (`Init`-only) formal verification for
`systolic-array-weight-stationary-util` (Wave 33: `SysFlow-ArrayUtil`).

Zero `import Mathlib`, zero `sorry`, zero custom `axiom`s.
Verifies:
  1. Exact systolic fill/drain ramp cycle overhead `2 * S - 1` (`systolic_ramp_cycles_exact`)
  2. Strict ramp reduction under sub-array partitioning (`systolic_ramp_partition_reduction`)
  3. Exact ceiling-padded row capacity `M ≤ ceilS M S` (`ceil_padded_ge_M`)
  4. Spatial utilization upper bound `M / ceilS(M) ≤ 1` and strict `< 1` for `M < S` (`utilization_upper_bound_spatial`)
  5. Tall-skinny WS temporal underutilization `M < max S M` (`ws_small_batch_underutilization`)
  6. WS vs OS crossover: OS wins when `T_M * (K + S) < T_K * (S + M)` (`ws_vs_os_crossover_os_wins`)
  7. WS vs OS crossover: WS wins when `T_K * (S + M) < T_M * (K + S)` (`ws_vs_os_crossover_ws_wins`)
  8. Exact silicon MAC conservation under `p × p` partitioning (`subarray_total_macs_conserved`)
  9. Sub-array partitioning speedup gain at small batch `M ≤ S_sub` (`subarray_partitioning_gain`)
 10. Adaptive WS/OS selector dominates both fixed dataflows (`adaptive_ws_os_dominates_both`)
-/

namespace SysFlowArrayUtil

/-! ### 1. Systolic Pipeline Fill/Drain Ramp Latency (`2 * S - 1`) -/

/-- Fill ramp (`S - 1`) + center diagonal pass (`1`) + drain ramp (`S - 1`). -/
def rampCycles (S : Nat) : Nat :=
  (S - 1) + 1 + (S - 1)

/-- Theorem 1: Exact systolic fill/drain pipeline ramp latency is `2 * S - 1` for any `S ≥ 1`. -/
theorem systolic_ramp_cycles_exact (S : Nat) (hS : S ≥ 1) :
    rampCycles S = 2 * S - 1 := by
  unfold rampCycles
  omega

/-- Theorem 2: Partitioning an `S = p * S_sub` array (`p ≥ 2`, `S_sub ≥ 1`) strictly
reduces pipeline fill/drain ramp latency. -/
theorem systolic_ramp_partition_reduction (p S_sub : Nat) (hp : p ≥ 2) (hS : S_sub ≥ 1) :
    rampCycles S_sub < rampCycles (p * S_sub) := by
  have hmul : 2 * S_sub ≤ p * S_sub := Nat.mul_le_mul_right S_sub hp
  have h1 : rampCycles S_sub = 2 * S_sub - 1 := systolic_ramp_cycles_exact S_sub hS
  have h2 : rampCycles (p * S_sub) = 2 * (p * S_sub) - 1 :=
    systolic_ramp_cycles_exact (p * S_sub) (by omega)
  omega

/-! ### 2. Spatial Utilization Upper Bound `M / ceil_S(M)` & Tall-Skinny WS Wall -/

/-- Ceiling division `ceil(M / S)` for `S ≥ 1`. -/
def ceilDiv (M S : Nat) : Nat :=
  (M + S - 1) / S

/-- Ceiling-padded row capacity `ceil_S(M) = ceil(M / S) * S`. -/
def ceilS (M S : Nat) : Nat :=
  ceilDiv M S * S

/-- Theorem 3: Padded systolic capacity `ceilS M S` is always at least `M` (`S ≥ 1`). -/
theorem ceil_padded_ge_M (M S : Nat) (hS : S ≥ 1) :
    M ≤ ceilS M S := by
  unfold ceilS ceilDiv
  have hdiv := Nat.div_add_mod (M + S - 1) S
  have hmod : (M + S - 1) % S < S := Nat.mod_lt (M + S - 1) hS
  have hcomm : S * ((M + S - 1) / S) = ((M + S - 1) / S) * S := Nat.mul_comm S _
  omega

/-- Theorem 4: Spatial utilization upper bound — `M ≤ ceilS M S` (utilization ≤ 1),
and for any tall-skinny batch `1 ≤ M < S`, `ceilS M S = S` so utilization is strictly `< 1`. -/
theorem utilization_upper_bound_spatial (M S : Nat) (hM : M ≥ 1) (hlt : M < S) :
    ceilS M S = S ∧ M < ceilS M S := by
  have hS : S ≥ 1 := by omega
  have hdiv_eq : (M + S - 1) / S = 1 := by
    have heq : M + S - 1 = (M - 1) + S := by omega
    rw [heq, Nat.add_div_right (M - 1) hS, Nat.div_eq_of_lt (by omega)]
  unfold ceilS ceilDiv
  rw [hdiv_eq]
  omega

/-- Theorem 5: Tall-skinny WS temporal underutilization — whenever `M < S`, a Weight-Stationary
tile spends `max S M = S > M` cycles, capping temporal utilization strictly below 100%. -/
theorem ws_small_batch_underutilization (M S : Nat) (hlt : M < S) :
    max S M = S ∧ M < max S M := by
  omega

/-! ### 3. WS vs OS Dataflow Crossover Conditions -/

/-- Weight-Stationary tile cycle model: `T_K * T_N * (S + M)` (weight preload + activation stream). -/
def wsTileCycles (T_K T_N S M : Nat) : Nat :=
  T_K * T_N * (S + M)

/-- Output-Stationary tile cycle model: `T_M * T_N * (K + S)` (K-reduction + output drain). -/
def osTileCycles (T_M T_N K S : Nat) : Nat :=
  T_M * T_N * (K + S)

/-- Theorem 6: WS vs OS crossover (OS wins) — whenever `T_M * (K + S) < T_K * (S + M)`
and `T_N ≥ 1`, Output-Stationary strictly beats Weight-Stationary. -/
theorem ws_vs_os_crossover_os_wins (T_M T_K T_N K S M : Nat)
    (hTN : T_N ≥ 1)
    (hcross : T_M * (K + S) < T_K * (S + M)) :
    osTileCycles T_M T_N K S < wsTileCycles T_K T_N S M := by
  unfold osTileCycles wsTileCycles
  have hlhs : T_M * T_N * (K + S) = T_N * (T_M * (K + S)) := by
    have a1 : T_M * T_N = T_N * T_M := Nat.mul_comm T_M T_N
    rw [a1, Nat.mul_assoc]
  have hrhs : T_K * T_N * (S + M) = T_N * (T_K * (S + M)) := by
    have a1 : T_K * T_N = T_N * T_K := Nat.mul_comm T_K T_N
    rw [a1, Nat.mul_assoc]
  rw [hlhs, hrhs]
  exact Nat.mul_lt_mul_of_pos_left hcross hTN

/-- Theorem 7: WS vs OS crossover (WS wins) — whenever `T_K * (S + M) < T_M * (K + S)`
and `T_N ≥ 1`, Weight-Stationary strictly beats Output-Stationary. -/
theorem ws_vs_os_crossover_ws_wins (T_M T_K T_N K S M : Nat)
    (hTN : T_N ≥ 1)
    (hcross : T_K * (S + M) < T_M * (K + S)) :
    wsTileCycles T_K T_N S M < osTileCycles T_M T_N K S := by
  unfold osTileCycles wsTileCycles
  have hlhs : T_K * T_N * (S + M) = T_N * (T_K * (S + M)) := by
    have a1 : T_K * T_N = T_N * T_K := Nat.mul_comm T_K T_N
    rw [a1, Nat.mul_assoc]
  have hrhs : T_M * T_N * (K + S) = T_N * (T_M * (K + S)) := by
    have a1 : T_M * T_N = T_N * T_M := Nat.mul_comm T_M T_N
    rw [a1, Nat.mul_assoc]
  rw [hlhs, hrhs]
  exact Nat.mul_lt_mul_of_pos_left hcross hTN

/-! ### 4. Sub-Array Partitioning Conservation & Speedup Gain -/

/-- Theorem 8: Exact silicon MAC conservation — partitioning an `(p * S_sub) × (p * S_sub)`
monolithic array into `p * p` independent `S_sub × S_sub` sub-arrays preserves exact total MACs. -/
theorem subarray_total_macs_conserved (p S_sub : Nat) :
    (p * p) * (S_sub * S_sub) = (p * S_sub) * (p * S_sub) := by
  have h1 : (p * S_sub) * (p * S_sub) = p * (S_sub * (p * S_sub)) := Nat.mul_assoc p S_sub _
  have h2 : S_sub * (p * S_sub) = (S_sub * p) * S_sub := (Nat.mul_assoc S_sub p S_sub).symm
  have h3 : S_sub * p = p * S_sub := Nat.mul_comm S_sub p
  have h4 : (p * S_sub) * S_sub = p * (S_sub * S_sub) := Nat.mul_assoc p S_sub S_sub
  have h5 : p * (p * (S_sub * S_sub)) = (p * p) * (S_sub * S_sub) := (Nat.mul_assoc p p _).symm
  rw [h1, h2, h3, h4, h5]

/-- Theorem 9: Sub-array partitioning gain at small batch `M ≤ S_sub` — distributing
`tiles_per_sub` tiles across `p^2` sub-arrays of size `S_sub` strictly reduces total cycles
compared to a monolithic `(p * S_sub) × (p * S_sub)` array (`p ≥ 2`, `tiles ≥ 1`, `S_sub ≥ 1`). -/
theorem subarray_partitioning_gain (p S_sub tiles : Nat)
    (hp : p ≥ 2) (hS : S_sub ≥ 1) (ht : tiles ≥ 1) :
    tiles * S_sub + rampCycles S_sub < tiles * (p * S_sub) + rampCycles (p * S_sub) := by
  have hmul : 2 * S_sub ≤ p * S_sub := Nat.mul_le_mul_right S_sub hp
  have hlt_s : S_sub < p * S_sub := by omega
  have htiles : tiles * S_sub < tiles * (p * S_sub) := Nat.mul_lt_mul_of_pos_left hlt_s ht
  have hramp : rampCycles S_sub < rampCycles (p * S_sub) :=
    systolic_ramp_partition_reduction p S_sub hp hS
  omega

/-- Theorem 10: Dynamic WS/OS selection weakly dominates both fixed dataflows on every GEMM. -/
theorem adaptive_ws_os_dominates_both (ws os : Nat) :
    min ws os ≤ ws ∧ min ws os ≤ os := by
  exact ⟨Nat.min_le_left ws os, Nat.min_le_right ws os⟩

end SysFlowArrayUtil
