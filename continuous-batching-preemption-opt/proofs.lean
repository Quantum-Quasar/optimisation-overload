/-
Machine-checked Lean 4 core (`Init`) proofs for `continuous-batching-preemption-opt` (Wave 18).
Pure Lean 4 Init only (no external libraries, no admitted goals, no custom axioms).

Formalizes:
1. Exact swap-vs-recompute crossover inequality at `L* = 3000` tokens (cleared-denominator Nat form)
2. General symbolic quadratic crossover monotonicity above threshold
3. Prefix-hit work reduction (linear suffix + quadratic attention conservation)
4. Pointwise hybrid-min dominance (`min(swap, recomp) ≤ swap` and `≤ recomp`)
5. Workload-level strict hybrid dominance over both Always-Swap and Always-Recompute on mixed traffic
6. Single-step and inductive trace KV-memory HBM capacity invariant (`used ≤ cap`)
7. Partial-chunked preemption eviction savings over full-request eviction
8. Admission-control queue stability bound vs overload live-lock divergence (`ρ > 1`)
-/

namespace ContinuousBatchingPreemptionOpt

/-- Helper: sum of a list of natural numbers. -/
def sumList : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumList xs

/-- Scaled recompute cost (units of 0.5 ns = 5e-7 ms, so `2e6 * ms`):
`T_recomp(L) = 0.20 + 0.012*L + 1.5e-6*L^2` ms
`=> 2e6 * T_recomp(L) = 400000 + 24000*L + 3*L*L`. -/
def recompCostScaled (L : Nat) : Nat :=
  3 * L * L + 24000 * L + 400000

/-- Scaled PCIe5 round-trip swap cost (units of 0.5 ns = 5e-7 ms, so `2e6 * ms`):
`T_swap(L) = 1.70 + 0.016*L` ms
`=> 2e6 * T_swap(L) = 3400000 + 32000*L`. -/
def swapCostScaled (L : Nat) : Nat :=
  32000 * L + 3400000

/-- Theorem 1: Exact swap-vs-recompute crossover at `L* = 3000` tokens.
- At `L = 3000`: exact tie (`recompCostScaled 3000 = swapCostScaled 3000 = 99400000`, i.e., `49.70 ms`).
- For all `L < 3000`: recompute is strictly cheaper than PCIe5 swap (`recomp < swap`).
- For all `L > 3000`: PCIe5 swap is strictly cheaper than recompute (`swap < recomp`). -/
theorem swap_vs_recompute_crossover_exact (L : Nat) :
    (L = 3000 → recompCostScaled L = swapCostScaled L) ∧
    (L < 3000 → recompCostScaled L < swapCostScaled L) ∧
    (L > 3000 → swapCostScaled L < recompCostScaled L) := by
  refine ⟨?_, ?_, ?_⟩
  · intro h
    subst h
    decide
  · intro hlt
    unfold recompCostScaled swapCostScaled
    have hsub : L + (3000 - L) = 3000 := by omega
    have hmul : (L + (3000 - L)) * (3 * L + 1000) = 3000 * (3 * L + 1000) := by
      rw [hsub]
    rw [Nat.add_mul, Nat.mul_add 3000] at hmul
    have hL : L * (3 * L + 1000) = 3 * L * L + 1000 * L := by
      rw [Nat.mul_add]
      have hcomm : L * (3 * L) = 3 * L * L := by
        rw [Nat.mul_left_comm, Nat.mul_assoc]
      have hcomm2 : L * 1000 = 1000 * L := Nat.mul_comm L 1000
      omega
    have h3000 : 3000 * (3 * L) = 9000 * L := by
      rw [← Nat.mul_assoc]
    rw [hL, h3000] at hmul
    have hpos : (3000 - L) * (3 * L + 1000) > 0 :=
      Nat.mul_pos (by omega) (by omega)
    omega
  · intro hgt
    unfold recompCostScaled swapCostScaled
    have hsub : 3000 + (L - 3000) = L := by omega
    have hmul : (3000 + (L - 3000)) * (3 * L + 1000) = L * (3 * L + 1000) := by
      rw [hsub]
    rw [Nat.add_mul, Nat.mul_add 3000] at hmul
    have hL : L * (3 * L + 1000) = 3 * L * L + 1000 * L := by
      rw [Nat.mul_add]
      have hcomm : L * (3 * L) = 3 * L * L := by
        rw [Nat.mul_left_comm, Nat.mul_assoc]
      have hcomm2 : L * 1000 = 1000 * L := Nat.mul_comm L 1000
      omega
    have h3000 : 3000 * (3 * L) = 9000 * L := by
      rw [← Nat.mul_assoc]
    rw [hL, h3000] at hmul
    have hpos : (L - 3000) * (3 * L + 1000) > 0 :=
      Nat.mul_pos (by omega) (by omega)
    omega

/-- Theorem 2: General symbolic quadratic crossover monotonicity.
For any hardware parameters `(c0, c1, c2)` and `(s0, s1)`:
if at sequence length `L`, recompute exceeds swap (`c2*L*L + c1*L + c0 > s1*L + s0`)
and marginal quadratic slope already dominates linear slope (`c2 * L + c1 ≥ s1`),
then for every longer sequence `L' ≥ L`, recompute strictly exceeds swap. -/
theorem general_quadratic_crossover_monotonicity
    (c0 c1 c2 s0 s1 L L' : Nat)
    (hcross : c2 * L * L + c1 * L + c0 > s1 * L + s0)
    (hslope : c2 * L + c1 ≥ s1)
    (hle : L ≤ L') :
    c2 * L' * L' + c1 * L' + c0 > s1 * L' + s0 := by
  obtain ⟨d, rfl⟩ : ∃ d, L' = L + d := ⟨L' - L, by omega⟩
  have h1 : c2 * (L + d) * (L + d) =
      c2 * L * L + c2 * L * d + c2 * d * L + c2 * d * d := by
    rw [Nat.mul_add c2 L d, Nat.add_mul, Nat.mul_add, Nat.mul_add]
    omega
  have h2 : c1 * (L + d) = c1 * L + c1 * d := Nat.mul_add c1 L d
  have h3 : s1 * (L + d) = s1 * L + s1 * d := Nat.mul_add s1 L d
  have hstep : s1 * d ≤ (c2 * L + c1) * d := Nat.mul_le_mul_right d hslope
  have hdist : (c2 * L + c1) * d = c2 * L * d + c1 * d := Nat.add_mul (c2 * L) c1 d
  omega

/-- Theorem 3: Prefix-hit work reduction.
When `L_p ≤ L` prefix tokens are pinned in GPU prefix cache, the uncached suffix
`L_u = L - L_p` satisfies `L_u ≤ L` and quadratic attention work `L^2 - L_p^2 ≤ L^2`.
Whenever `L_p ≥ 1`, both uncached linear work and quadratic attention work strictly drop. -/
theorem prefix_hit_work_reduction (L L_p : Nat) (hle : L_p ≤ L) :
    (L - L_p ≤ L ∧ L * L - L_p * L_p ≤ L * L) ∧
    (L_p ≥ 1 → L - L_p < L ∧ L * L - L_p * L_p < L * L) := by
  refine ⟨⟨by omega, by omega⟩, ?_⟩
  intro hpos
  have hsq_pos : L_p * L_p ≥ 1 := Nat.mul_pos hpos hpos
  have hsq_le : L_p * L_p ≤ L * L := Nat.mul_le_mul hle hle
  omega

/-- Theorem 4: Pointwise hybrid-min dominance.
The per-request hybrid cost selector `min swap recomp` never exceeds either
Always-Swap (`swap`) or Always-Recompute (`recomp`). -/
theorem hybrid_min_dominance (swap recomp : Nat) :
    min swap recomp ≤ swap ∧ min swap recomp ≤ recomp := by
  omega

/-- Helper: workload-level hybrid dominance over a list of `(swap, recomp)` pairs. -/
theorem hybrid_list_le (reqs : List (Nat × Nat)) :
    sumList (reqs.map (fun p => min p.1 p.2)) ≤ sumList (reqs.map (fun p => p.1)) ∧
    sumList (reqs.map (fun p => min p.1 p.2)) ≤ sumList (reqs.map (fun p => p.2)) := by
  induction reqs with
  | nil =>
    simp [sumList]
  | cons hd tl ih =>
    simp only [List.map, sumList]
    omega

/-- Theorem 5: Strict workload-level dominance of `HybridPreempt-SLO` on mixed traffic.
On any mixed workload containing at least one short request (`r1 < s1`, where recompute wins)
and one long request (`s2 < r2`, where swap wins), `HybridPreempt-SLO` achieves strictly
lower total preemption latency than BOTH Always-Swap AND Always-Recompute. -/
theorem hybrid_strict_workload_dominance
    (s1 r1 s2 r2 : Nat)
    (rest : List (Nat × Nat))
    (hshort : r1 < s1)
    (hlong : s2 < r2) :
    let reqs := (s1, r1) :: (s2, r2) :: rest
    sumList (reqs.map (fun p => min p.1 p.2)) < sumList (reqs.map (fun p => p.1)) ∧
    sumList (reqs.map (fun p => min p.1 p.2)) < sumList (reqs.map (fun p => p.2)) := by
  intro reqs
  have hrest := hybrid_list_le rest
  simp only [reqs, List.map, sumList]
  omega

/-- Single-step KV-cache HBM usage transition under watermark admission + eviction. -/
def kvStep (used cap admit evict : Nat) : Nat :=
  if (used - evict) + admit ≤ cap then (used - evict) + admit else (used - evict)

/-- Theorem 6a: Single-step KV-memory HBM capacity invariant.
If `used ≤ cap`, then `kvStep used cap admit evict ≤ cap` for any `(admit, evict)`. -/
theorem kv_memory_capacity_invariant_step (used cap admit evict : Nat) (h : used ≤ cap) :
    kvStep used cap admit evict ≤ cap := by
  unfold kvStep
  split <;> omega

/-- Multi-step KV-cache trace execution. -/
def kvTrace (used cap : Nat) : List (Nat × Nat) → Nat
  | [] => used
  | (admit, evict) :: tl => kvTrace (kvStep used cap admit evict) cap tl

/-- Theorem 6b: Inductive KV-memory HBM capacity invariant across arbitrary traces.
Starting from any valid state `used ≤ cap`, HBM KV usage NEVER exceeds `cap`
across any finite sequence of admissions and preemptions. -/
theorem kv_memory_capacity_invariant_trace
    (events : List (Nat × Nat)) (used cap : Nat) (h : used ≤ cap) :
    kvTrace used cap events ≤ cap := by
  induction events generalizing used with
  | nil => exact h
  | cons hd tl ih =>
    simp only [kvTrace]
    exact ih (kvStep used cap hd.1 hd.2) (kv_memory_capacity_invariant_step used cap hd.1 hd.2 h)

/-- Theorem 7: Partial-chunked preemption savings over full-request eviction.
When HBM deficit `d` is strictly smaller than the victim request's allocated blocks `reqBlocks`,
evicting only `d` blocks preserves `reqBlocks - d ≥ 1` resident blocks and strictly reduces
wasted preemption work (`costPerBlock * d < costPerBlock * reqBlocks`) for `costPerBlock ≥ 1`. -/
theorem partial_chunked_eviction_savings
    (d reqBlocks costPerBlock : Nat)
    (hlt : d < reqBlocks)
    (hc : costPerBlock ≥ 1) :
    reqBlocks - d ≥ 1 ∧
    d + (reqBlocks - d) = reqBlocks ∧
    costPerBlock * d < costPerBlock * reqBlocks := by
  refine ⟨by omega, by omega, ?_⟩
  exact Nat.mul_lt_mul_of_pos_left hlt hc

/-- Queue evolution over `t` steps with constant arrival `arr` and service `srv`. -/
def queueAfter (q0 arr srv : Nat) : Nat → Nat
  | 0 => q0
  | t + 1 => queueAfter q0 arr srv t + arr - srv

/-- Theorem 8: Admission-control queue stability vs overload live-lock divergence.
1. Under admission control (`admit ≤ srv`), the queue never grows above `q0`:
   `queueAfter q0 admit srv t ≤ q0` for all `t`.
2. Under overload without admission control (`arr > srv`, i.e., `ρ = arr / srv > 1`),
   the backlog grows linearly without bound:
   `queueAfter q0 arr srv t = q0 + t * (arr - srv)` for all `t`. -/
theorem admission_control_queue_stability (q0 arr srv t : Nat) :
    (arr ≤ srv → queueAfter q0 arr srv t ≤ q0) ∧
    (arr > srv → queueAfter q0 arr srv t = q0 + t * (arr - srv)) := by
  constructor
  · intro hle
    induction t with
    | zero => simp [queueAfter]
    | succ k ih =>
      simp only [queueAfter]
      omega
  · intro hgt
    induction t with
    | zero => simp [queueAfter]
    | succ k ih =>
      simp only [queueAfter]
      rw [ih]
      have hmul : (k + 1) * (arr - srv) = k * (arr - srv) + (arr - srv) := by
        rw [Nat.add_mul, Nat.one_mul]
      omega

end ContinuousBatchingPreemptionOpt
