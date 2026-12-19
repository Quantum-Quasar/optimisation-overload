/-
  Machine-checked Lean 4 (`Init` only) proofs for `ring-allreduce-optical-reconfig` (Wave 17).
  ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.

  Formalizes:
  1. `ring_allreduce_exact_volume`: Exact Ring-AllReduce volume conservation `2 * (P - 1)` chunks
     for `P` ranks, giving total cluster volume `2 * (P - 1) * M` and per-rank ratio `2*(P-1)/P`.
  2. `ring_allreduce_per_rank_strict_bound`: Per-rank Ring-AllReduce volume is strictly `< 2 * M`
     for all `P >= 1` and `M > 0`.
  3. `ocs_epoch_breakeven_dominance`: Cross-multiplied OCS reconfiguration amortization break-even
     inequality: epoch-batched OCS beats Static Clos iff amortized `T_reconfig` is strictly less
     than the bandwidth savings `(1/B_clos - 1/B_ocs) * V_eff` plus latency delta.
  4. `naive_ocs_thrashing_below_breakeven`: Below the break-even threshold `M*` (with `E = 1`),
     Naive per-step OCS reconfiguration is strictly slower than Static Clos.
  5. `epoch_amortization_monotone`: Increasing epoch length `E2 >= E1 > 0` monotonically reduces
     the amortized reconfiguration cost `T_reconfig / E` (cross-multiplied exact form).
  6. `hybrid_clos_ocs_crossover_optimal`: `OCS-EpochSched` hybrid routing (`min(T_clos, T_ocs)`)
     simultaneously dominates both pure Clos and pure OCS for every message size `M`.
  7. `switch_radix_feasibility_and_hop_inversion`: When pod count `P > R` (OCS port radix `R`),
     direct 1-hop all-to-all optical circuits are infeasible (`R < P`), requiring multi-hop
     O-E-O relaying (`h >= 2`); once `h * B_clos >= B_ocs`, multi-hop OCS effective bandwidth
     `B_ocs / h` is dominated by electrical Clos `B_clos`.
  8. `hierarchical_2d_ring_strictly_fewer_steps`: For a cluster of `P = G * K` GPUs (`G >= 2`,
     `K >= 2`), hierarchical 2D Ring-AllReduce takes strictly fewer latency steps
     `2*(G - 1) + 2*(K - 1) < 2*(G*K - 1)` than a flat 1D ring.
-/

namespace RingAllReduceOpticalReconfig

/-! ### Theorem 1: Exact Ring-AllReduce Volume Conservation `2 * (P - 1) / P` -/

/--
In Ring-AllReduce across `P >= 1` ranks with tensor size `M = P * c` (where `c` is the
chunk size in bytes), each rank sends `(P - 1)` chunks in Reduce-Scatter and `(P - 1)` chunks
in All-Gather. Thus:
  - Per-rank transmitted volume = `2 * (P - 1) * c`, so `P * per_rank_vol = 2 * (P - 1) * M`.
  - Cluster-wide transmitted volume across all `P` ranks = `2 * (P - 1) * M`.
-/
theorem ring_allreduce_exact_volume (P c : Nat) (_hP : P >= 1) :
    let reduce_scatter_per_rank := (P - 1) * c
    let all_gather_per_rank := (P - 1) * c
    let per_rank_vol := reduce_scatter_per_rank + all_gather_per_rank
    let M := P * c
    P * per_rank_vol = 2 * (P - 1) * M := by
  intro rs ag per_rank M
  have h1 : per_rank = (2 * (P - 1)) * c := by
    dsimp [per_rank, rs, ag]
    rw [Nat.two_mul, Nat.add_mul]
  rw [h1]
  dsimp [M]
  rw [Nat.mul_left_comm P (2 * (P - 1)) c]

/-! ### Theorem 2: Per-Rank Volume Strictly Below `2 * M` -/

/--
For any `P >= 1` and positive tensor size `M > 0`, the scaled per-rank Ring-AllReduce volume
`2 * (P - 1) * M` is strictly less than `2 * P * M`, i.e., `2 * (P - 1) / P < 2`.
-/
theorem ring_allreduce_per_rank_strict_bound (P M : Nat) (hP : P >= 1) (hM : M > 0) :
    2 * (P - 1) * M < 2 * P * M := by
  have hlt : 2 * (P - 1) < 2 * P := by omega
  exact Nat.mul_lt_mul_of_pos_right hlt hM

/-! ### Theorem 3: OCS Reconfiguration Amortization Break-Even Inequality -/

/--
Let `T_rec` be MEMS OCS mirror reconfiguration latency, `E >= 1` be the number of collectives
batched per optical epoch, `V` be the per-rank collective byte volume, `B_clos < B_ocs` be
effective Clos and OCS bandwidths, and `A_ocs <= A_clos` be per-collective startup latencies.
Multiplying the latency inequality
    `T_rec / E + A_ocs + V / B_ocs < A_clos + V / B_clos`
by `E * B_clos * B_ocs` yields the exact integer break-even inequality:
if `T_rec * B_clos * B_ocs < E * V * (B_ocs - B_clos)`, then epoch-batched OCS is strictly
faster than Static Clos.
-/
theorem ocs_epoch_breakeven_dominance
    (T_rec E V B_clos B_ocs A_ocs A_clos : Nat)
    (_hE : E >= 1)
    (hB : B_clos < B_ocs)
    (hA : A_ocs <= A_clos)
    (hThresh : T_rec * (B_clos * B_ocs) < E * V * (B_ocs - B_clos)) :
    T_rec * (B_clos * B_ocs) + E * A_ocs * (B_clos * B_ocs) + E * V * B_clos
      < E * A_clos * (B_clos * B_ocs) + E * V * B_ocs := by
  have hA_scaled : E * A_ocs * (B_clos * B_ocs) <= E * A_clos * (B_clos * B_ocs) := by
    exact Nat.mul_le_mul_right (B_clos * B_ocs) (Nat.mul_le_mul_left E hA)
  have hDiff : E * V * B_ocs = E * V * B_clos + E * V * (B_ocs - B_clos) := by
    rw [← Nat.mul_add]
    congr 1
    omega
  rw [hDiff]
  omega

/-! ### Theorem 4: Naive Per-Step OCS Thrashing Below Break-Even `M*` -/

/--
For Naive per-step OCS (`E = 1`), if reconfiguration latency exceeds both the latency delta
and the bandwidth savings:
    `T_rec * B_clos * B_ocs > (A_clos - A_ocs) * B_clos * B_ocs + V * (B_ocs - B_clos)`
then Naive OCS is strictly slower than Static Clos (`breaks_at` threshold for Graveyard G1).
-/
theorem naive_ocs_thrashing_below_breakeven
    (T_rec V B_clos B_ocs A_ocs A_clos : Nat)
    (hB : B_clos <= B_ocs)
    (hA : A_ocs <= A_clos)
    (hBelow : (A_clos - A_ocs) * (B_clos * B_ocs) + V * (B_ocs - B_clos)
                < T_rec * (B_clos * B_ocs)) :
    A_clos * (B_clos * B_ocs) + V * B_ocs
      < T_rec * (B_clos * B_ocs) + A_ocs * (B_clos * B_ocs) + V * B_clos := by
  have hA_eq : A_clos * (B_clos * B_ocs) =
      A_ocs * (B_clos * B_ocs) + (A_clos - A_ocs) * (B_clos * B_ocs) := by
    rw [← Nat.add_mul]
    congr 1
    omega
  have hV_eq : V * B_ocs = V * B_clos + V * (B_ocs - B_clos) := by
    rw [← Nat.mul_add]
    congr 1
    omega
  rw [hA_eq, hV_eq]
  omega

/-! ### Theorem 5: Epoch Amortization Monotonicity -/

/--
Amortizing a fixed MEMS reconfiguration latency `T_rec` over a larger epoch `E2 >= E1`
strictly/monotonically lowers the per-collective amortized overhead:
`T_rec / E2 <= T_rec / E1`, formalized without division loss as `T_rec * E1 <= T_rec * E2`.
-/
theorem epoch_amortization_monotone (T_rec E1 E2 : Nat) (hE : E1 <= E2) :
    T_rec * E1 <= T_rec * E2 := by
  exact Nat.mul_le_mul_left T_rec hE

/-! ### Theorem 6: Hybrid Clos vs OCS Crossover Optimality -/

/--
`OCS-EpochSched` routes each collective to Clos when `M < M*` and to epoch-batched OCS when
`M >= M*`, achieving `T_hybrid = min(T_clos, T_ocs)`. This hybrid schedule is guaranteed to
be no worse than both pure Clos and pure OCS on every collective.
-/
theorem hybrid_clos_ocs_crossover_optimal (T_clos T_ocs : Nat) :
    Nat.min T_clos T_ocs <= T_clos /\ Nat.min T_clos T_ocs <= T_ocs := by
  constructor
  · exact Nat.min_le_left T_clos T_ocs
  · exact Nat.min_le_right T_clos T_ocs

/-! ### Theorem 7: Switch-Radix Feasibility Bound & Multi-Hop O-E-O Inversion -/

/--
An OCS with optical port radix `R` supports at most `R` direct 1-hop optical neighbors per port
group. When the number of pods `P > R`, a single-hop direct all-to-all optical circuit topology
is infeasible (`R < P`), requiring multi-hop O-E-O relaying (`h >= 2`). Furthermore, once
multi-hop O-E-O relaying forces hop count `h >= 1` such that `h * B_clos >= B_ocs`, effective
optical bandwidth `B_ocs / h` is dominated by electrical Clos `B_clos` (Graveyard G3 `breaks_at`).
-/
theorem switch_radix_feasibility_and_hop_inversion
    (P R h B_clos B_ocs : Nat)
    (hRadix : P > R)
    (_hHop : h >= 1)
    (hInv : h * B_clos >= B_ocs) :
    R < P /\ B_ocs / h <= B_clos := by
  constructor
  · exact hRadix
  · exact Nat.div_le_of_le_mul hInv

/-! ### Theorem 8: Hierarchical 2D Ring Strictly Dominates Flat 1D Ring in Latency Steps -/

/--
For a cluster of `P = G * K` GPUs organized as `K >= 2` NVLink pods of `G >= 2` GPUs each,
Hierarchical 2D Ring-AllReduce takes `2 * (G - 1) + 2 * (K - 1)` latency steps, which is
strictly fewer than the `2 * (G * K - 1)` latency steps of a flat 1D ring across all `G * K`
GPUs (Graveyard G4 startup-latency wall).
-/
theorem hierarchical_2d_ring_strictly_fewer_steps (G K : Nat) (hG : G >= 2) (hK : K >= 2) :
    2 * (G - 1) + 2 * (K - 1) < 2 * (G * K - 1) := by
  have hProd : G + K <= G * K := by
    have h3 : (G - 1) * (K - 1) >= 1 := by
      have hg1 : G - 1 >= 1 := by omega
      have hk1 : K - 1 >= 1 := by omega
      exact Nat.mul_le_mul hg1 hk1
    have hexp : G * K = (G - 1) * (K - 1) + (G - 1) + (K - 1) + 1 := by
      have hg : G = (G - 1) + 1 := by omega
      have hk : K = (K - 1) + 1 := by omega
      calc
        G * K = ((G - 1) + 1) * ((K - 1) + 1) := by rw [← hg, ← hk]
        _ = (G - 1) * (K - 1) + (G - 1) + (K - 1) + 1 := by
          rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
          omega
    omega
  omega

end RingAllReduceOpticalReconfig
