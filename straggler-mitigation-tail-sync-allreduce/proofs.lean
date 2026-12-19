/-
  Machine-Checked Lean 4 Core Proofs for `straggler-mitigation-tail-sync-allreduce` (Wave 31).
  Topic: Straggler Detection & Elastic Micro-Batch Shedding in Synchronous AllReduce
  (`TailShed-StragglerAR`).

  Verified with pure Lean 4 core (`/home/spark/.elan/bin/lean` v4.37.1,
  ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s).

  All continuous quantities are represented in exact integer/natural fixed-point units
  (e.g., milliseconds, micro-batches, basis points) so every theorem is kernel-checked
  with zero floating-point gaps.

  Theorems formalized (11 core theorems):
  1. `order_stat_tail_barrier_ge_member`:
     For any list of GPU step times, the synchronous AllReduce barrier `listMax times`
     is at least as large as every member `t ∈ times` (single-straggler tail dominance).
  2. `straggler_barrier_dominance`:
     A single straggler taking `gamma * m * t0` forces the synchronous barrier to be
     at least `gamma * m * t0` even if all other GPUs finish in `m * t0`.
  3. `global_batch_conservation_donor_spread`:
     Shedding `d <= m` micro-batches from a straggler and assigning `+1` micro-batch to
     each of `d` healthy donor GPUs (with `r` untouched healthy GPUs) strictly conserves
     global batch size: `(m - d) + d * (m + 1) + r * m = (1 + d + r) * m`.
  4. `global_batch_conservation_multi_straggler`:
     Shedding `d` micro-batches from each of `k` stragglers onto `k * d` healthy donors
     strictly conserves global batch size across the full fleet `N = k + k * d + r`.
  5. `optimal_shed_balances_straggler`:
     Setting remaining micro-batches `m_rem = m / gamma` guarantees `gamma * m_rem <= m`,
     so the straggler's compute time `gamma * m_rem * t0 <= m * t0` never exceeds healthy GPUs.
  6. `elastic_shedding_throughput_recovery`:
     Whenever `gamma * (m - d) <= m + 1` and `(m + 1) * t0 + c_shed < gamma * m * t0`,
     elastic micro-batch shedding strictly reduces step barrier time vs unmitigated sync.
  7. `shedding_crossover_threshold`:
     Exact necessary & sufficient crossover condition for shedding `d` micro-batches
     to strictly beat unmitigated sync: `max (gamma * (m - d) * t0) ((m + 1) * t0) + c_shed < gamma * m * t0`.
  8. `static_timeout_drop_loses_batch_size`:
     Static timeout dropping `k >= 1` stragglers without redistribution strictly shrinks
     effective global batch size `(N - k) * m < N * m`.
  9. `naive_drain_transient_loss_wall`:
     For a transient straggler of duration `D`, naive full-node drain with rebuild cost
     `tDrain` is strictly slower than elastic shedding with per-step overhead `deltaStep`
     whenever `D * deltaStep < tDrain`.
  10. `cusum_nonneg_invariant`:
      One-sided CUSUM statistic `cusumStep s z = max 0 (s + z)` is always `>= 0`.
  11. `cusum_detection_latency_bound`:
      Under constant excess residual `e > 0` per step from `s0 = 0`, after `T` steps
      the CUSUM statistic reaches `T * e`, guaranteeing detection (`> H`) once `H < T * e`.
-/

namespace TailShedStragglerAR

/-! ## 1. Order-Statistic Tail Barrier Bound -/

/-- Synchronous barrier time across a fleet of GPU step times (maximum order statistic). -/
def listMax : List Nat -> Nat
  | []      => 0
  | x :: xs => max x (listMax xs)

/-- Theorem 1: Synchronous barrier `listMax times` is `>=` every GPU's step time. -/
theorem order_stat_tail_barrier_ge_member (t : Nat) (times : List Nat) (h : t ∈ times) :
    t <= listMax times := by
  induction times with
  | nil =>
      cases h
  | cons x xs ih =>
      simp only [listMax]
      cases h with
      | head =>
          exact Nat.le_max_left t (listMax xs)
      | tail _ hmem =>
          exact Nat.le_trans (ih hmem) (Nat.le_max_right x (listMax xs))

/-- Theorem 2: Single-straggler dominance in synchronous AllReduce.
    If one GPU has step time `gamma * m * t0` inside `times`, the entire fleet waits
    at least `gamma * m * t0 + tAR`. -/
theorem straggler_barrier_dominance
    (gamma m t0 tAR : Nat) (times : List Nat)
    (h_strag : gamma * m * t0 ∈ times) :
    gamma * m * t0 + tAR <= listMax times + tAR := by
  have hle := order_stat_tail_barrier_ge_member (gamma * m * t0) times h_strag
  omega

/-! ## 2. Exact Global Batch-Size Conservation Under Elastic Shedding -/

/-- Theorem 3: Exact global batch-size conservation when shedding `d <= m` micro-batches
    from 1 straggler onto `d` healthy donor GPUs (with `r` untouched GPUs). -/
theorem global_batch_conservation_donor_spread
    (m d r : Nat)
    (hd : d <= m) :
    (m - d) + d * (m + 1) + r * m = (1 + d + r) * m := by
  have h1 : d * (m + 1) = d * m + d := by
    rw [Nat.mul_add, Nat.mul_one]
  have h2 : (1 + d + r) * m = m + d * m + r * m := by
    rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]
  rw [h1, h2]
  omega

/-- Theorem 4: General multi-straggler fleet batch conservation.
    Shedding `d <= m` micro-batches from each of `k` stragglers onto `k * d` healthy donors
    (leaving `r` untouched healthy GPUs) conserves total global micro-batches exactly. -/
theorem global_batch_conservation_multi_straggler
    (k m d r : Nat)
    (hd : d <= m) :
    k * (m - d) + (k * d) * (m + 1) + r * m = (k + k * d + r) * m := by
  have h1 : k * (m - d) + k * d = k * m := by
    rw [← Nat.mul_add, Nat.sub_add_cancel hd]
  have h2 : (k * d) * (m + 1) = (k * d) * m + k * d := by
    rw [Nat.mul_add, Nat.mul_one]
  have h3 : (k + k * d + r) * m = k * m + (k * d) * m + r * m := by
    rw [Nat.add_mul, Nat.add_mul]
  rw [h2, h3]
  omega

/-! ## 3. Elastic Shedding Throughput Recovery & Crossover Threshold -/

/-- Theorem 5: Optimal remaining micro-batch count `m / gamma` brings the straggler
    at or below healthy-GPU compute time (`gamma * (m / gamma) * t0 <= m * t0`). -/
theorem optimal_shed_balances_straggler (gamma m t0 : Nat) :
    gamma * (m / gamma) * t0 <= m * t0 := by
  have hdiv : gamma * (m / gamma) <= m := Nat.mul_div_le m gamma
  exact Nat.mul_le_mul_right t0 hdiv

/-- Theorem 6: Elastic shedding strictly recovers throughput over unmitigated sync. -/
theorem elastic_shedding_throughput_recovery
    (gamma m d t0 cShed : Nat)
    (h_bal : gamma * (m - d) <= m + 1)
    (h_cross : (m + 1) * t0 + cShed < gamma * m * t0) :
    max (gamma * (m - d) * t0) ((m + 1) * t0) + cShed < gamma * m * t0 := by
  have h_le : gamma * (m - d) * t0 <= (m + 1) * t0 := Nat.mul_le_mul_right t0 h_bal
  rw [Nat.max_eq_right h_le]
  exact h_cross

/-- Theorem 7: Exact shedding crossover condition (if and only if).
    Shedding `d` micro-batches with dispatch overhead `cShed` beats unmitigated sync
    iff both the straggler's residual time and donor time plus `cShed` are `< gamma * m * t0`. -/
theorem shedding_crossover_threshold
    (gamma m d t0 cShed : Nat) :
    max (gamma * (m - d) * t0) ((m + 1) * t0) + cShed < gamma * m * t0 ↔
      gamma * (m - d) * t0 + cShed < gamma * m * t0 ∧
      (m + 1) * t0 + cShed < gamma * m * t0 := by
  constructor
  · intro h
    constructor
    · have h1 := Nat.le_max_left (gamma * (m - d) * t0) ((m + 1) * t0)
      omega
    · have h2 := Nat.le_max_right (gamma * (m - d) * t0) ((m + 1) * t0)
      omega
  · rintro ⟨h1, h2⟩
    by_cases hle : gamma * (m - d) * t0 <= (m + 1) * t0
    · rw [Nat.max_eq_right hle]; exact h2
    · have hge : (m + 1) * t0 <= gamma * (m - d) * t0 := Nat.le_of_not_ge hle
      rw [Nat.max_eq_left hge]; exact h1

/-- Concrete check: `gamma = 3`, `m = 8`, `d = 6`, `t0 = 40 ms`, `cShed = 5 ms`:
    shedding cuts barrier from `960 ms` to `365 ms` (`2.63x` faster). -/
theorem concrete_3x_straggler_shed_beats_sync :
    max (3 * (8 - 6) * 40) ((8 + 1) * 40) + 5 < 3 * 8 * 40 := by
  decide

/-! ## 4. Baseline Failure Walls (Static Timeout Drop & Naive Full-Node Drain) -/

/-- Theorem 8: Static timeout dropping `k >= 1` stragglers strictly loses global batch size. -/
theorem static_timeout_drop_loses_batch_size
    (N k m : Nat)
    (hk : 1 <= k)
    (hN : k <= N)
    (hm : 0 < m) :
    (N - k) * m < N * m := by
  exact Nat.mul_lt_mul_of_pos_right (by omega : N - k < N) hm

/-- Theorem 9: Naive full-node drain with rebuild tax `tDrain` loses to elastic shedding
    over a transient straggler of duration `D` whenever `D * deltaStep < tDrain`. -/
theorem naive_drain_transient_loss_wall
    (D baseTotal deltaStep tDrain : Nat)
    (h_wall : D * deltaStep < tDrain) :
    baseTotal + D * deltaStep < baseTotal + tDrain := by
  omega

/-! ## 5. One-Sided CUSUM Detector Invariant & Detection Latency Bound -/

/-- One-sided CUSUM update `S_{t+1} = max(0, S_t + z_t)`. -/
def cusumStep (s z : Int) : Int :=
  if 0 <= s + z then s + z else 0

/-- Theorem 10: CUSUM statistic is always non-negative. -/
theorem cusum_nonneg_invariant (s z : Int) :
    0 <= cusumStep s z := by
  unfold cusumStep
  split
  · assumption
  · omega

/-- Repeated CUSUM under constant positive drift excess `e > 0` for `n` steps. -/
def cusumDrift (s0 e : Int) : Nat -> Int
  | 0     => s0
  | n + 1 => cusumStep (cusumDrift s0 e n) e

/-- Theorem 11: Under constant positive excess `e > 0` from `s0 = 0`, CUSUM grows linearly
    as `n * e`, guaranteeing threshold crossing `H < cusumDrift 0 e n` once `H < n * e`. -/
theorem cusum_detection_latency_bound (e H : Int) (n : Nat) (he : 0 < e) (h_cross : H < (n : Int) * e) :
    H < cusumDrift 0 e n := by
  have h_lin : ∀ k : Nat, cusumDrift 0 e k = (k : Int) * e := by
    intro k
    induction k with
    | zero =>
        simp [cusumDrift]
    | succ k' ih =>
        simp only [cusumDrift, ih, cusumStep]
        have h_nonneg : 0 <= (k' : Int) * e + e := by
          have hk0 : (0 : Int) <= (k' : Int) := Int.natCast_nonneg k'
          have hmul : 0 <= (k' : Int) * e := Int.mul_nonneg hk0 (by omega)
          omega
        simp [h_nonneg, Int.add_mul, Int.one_mul]
  rw [h_lin n]
  exact h_cross

end TailShedStragglerAR
