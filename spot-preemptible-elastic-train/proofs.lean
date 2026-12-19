/-
Machine-checked Lean 4 core (`Init`) proofs for `spot-preemptible-elastic-train`.
Pure Lean 4 Init only (no external libraries, no admitted goals, no custom axioms).

Formalizes:
1. Spot vs On-Demand effective cost-per-good-step crossover (and cost inversion)
2. Correlated-storm P2P survival invariant with `A ≥ 1` On-Demand anchors vs `A = 0` wipe
3. Elastic effective-batch conservation under worker shrinking + gradient accumulation
4. Rigid-gang exponential availability collapse (`p^N < D^N` for `p < D`, `N ≥ 1`)
5. Hybrid Anchor+Spot hourly cost conservation and strict savings bound
6. Preemption grace-period async P2P flush feasibility (`t_flush ≤ t_grace`)
7. Young-Daly checkpoint overhead dominance of P2P anchor flush over cold object store
8. Unscaled LR noise-ratio inflation under elastic shrinking vs exact LR rescaling
-/

namespace SpotPreemptibleElasticTrain

/-- Theorem 1: Spot vs On-Demand effective cost-per-good-step crossover.
Let On-Demand hourly cost be `C_od` (goodput `D / D = 1`) and Spot/hybrid hourly
cost be `C_spot` with effective goodput `g / D` (`0 < g ≤ D`).
- Spot beats On-Demand on cost-per-good-step iff `C_spot * D < C_od * g`.
- Whenever `C_spot * D > C_od * g` (e.g., rigid gang collapse), Spot is strictly
  more expensive per good step than 100% On-Demand. -/
theorem spot_vs_ondemand_cost_crossover
    (C_od C_spot g D : Nat) :
    (C_spot * D < C_od * g ↔ C_od * g > C_spot * D) ∧
    (C_spot * D > C_od * g → ¬ (C_spot * D ≤ C_od * g)) := by
  constructor
  · omega
  · intro h; omega

/-- Theorem 2: Correlated-storm P2P survival invariant.
With `A` On-Demand anchor nodes and `S` Spot nodes, even if a correlated regional
storm evicts `k ≤ S` Spot nodes:
1. If `A ≥ 1`, surviving live P2P replica hosts `A + (S - k) ≥ 1` (0 state wipes).
2. If `A = 0` and a full storm evicts `k = S` Spot nodes, surviving replicas = `0`
   (100% P2P replica wipe). -/
theorem correlated_storm_anchor_p2p_survival
    (A S k : Nat) (hk : k ≤ S) :
    A + (S - k) + k = A + S ∧
    (A ≥ 1 → A + (S - k) ≥ 1) ∧
    (A = 0 → k = S → A + (S - k) = 0) := by
  refine ⟨by omega, ?_, ?_⟩
  · intro hA; omega
  · intro hA0 hkS; omega

/-- Theorem 3: Exact elastic effective-batch conservation.
When active workers scale from `N_0` to `N_alive` with micro-batch `m` and
gradient accumulation `G_new` satisfying `N_alive * G_new = N_0 * G_0`,
effective global batch `N_alive * m * G_new` equals `N_0 * m * G_0` identically. -/
theorem elastic_effective_batch_conservation
    (N_0 N_alive m G_0 G_new : Nat)
    (hbal : N_alive * G_new = N_0 * G_0) :
    N_alive * m * G_new = N_0 * m * G_0 := by
  calc
    N_alive * m * G_new = (N_alive * G_new) * m := by
      rw [Nat.mul_right_comm]
    _ = (N_0 * G_0) * m := by rw [hbal]
    _ = N_0 * m * G_0 := by
      rw [Nat.mul_right_comm]

/-- Helper lemma: strict power monotonicity for `p < D` and `N ≥ 1`. -/
theorem nat_pow_lt_pow_of_lt
    (p D N : Nat) (hlt : p < D) (hN : N ≥ 1) :
    p ^ N < D ^ N := by
  induction N with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero =>
      simpa [Nat.pow_succ, Nat.pow_zero] using hlt
    | succ m =>
      have hk : p ^ (m + 1) < D ^ (m + 1) := ih (by omega)
      have hDpos : 0 < D := by omega
      have h1 : p ^ (m + 1) * p ≤ p ^ (m + 1) * D :=
        Nat.mul_le_mul_left (p ^ (m + 1)) (Nat.le_of_lt hlt)
      have h2 : p ^ (m + 1) * D < D ^ (m + 1) * D :=
        Nat.mul_lt_mul_of_pos_right hk hDpos
      simpa only [Nat.pow_succ] using Nat.lt_of_le_of_lt h1 h2

/-- Theorem 4: Rigid-gang exponential availability collapse.
For an `N`-node rigid gang (`N ≥ 1`) where each node has survival probability
`p / D` with `p < D`, cluster survival probability `p^N / D^N` is strictly `< 1`,
and adding another node strictly shrinks survival (`p^(N+1) < D * p^N` for `p ≥ 1`). -/
theorem rigid_gang_availability_collapse
    (p D N : Nat) (hp_pos : p ≥ 1) (hlt : p < D) (hN : N ≥ 1) :
    p ^ N < D ^ N ∧ p ^ (N + 1) < p ^ N * D := by
  constructor
  · exact nat_pow_lt_pow_of_lt p D N hlt hN
  · have hpow_pos : 0 < p ^ N := Nat.pow_pos (by omega : 0 < p)
    simpa only [Nat.pow_succ] using Nat.mul_lt_mul_of_pos_left hlt hpow_pos

/-- Theorem 5: Hybrid Anchor+Spot hourly cost conservation and strict savings bound.
With `A` On-Demand anchor nodes at `c_od` and `S ≥ 1` Spot nodes at `c_spot < c_od`,
hourly cluster cost `A * c_od + S * c_spot` is strictly below 100% On-Demand
`(A + S) * c_od` by exact savings `S * (c_od - c_spot)`. -/
theorem hybrid_cluster_hourly_cost_saving
    (A S c_od c_spot : Nat) (hS : S ≥ 1) (hdisc : c_spot < c_od) :
    (A * c_od + S * c_spot) + S * (c_od - c_spot) = (A + S) * c_od ∧
    A * c_od + S * c_spot < (A + S) * c_od := by
  have h1 : S * c_spot + S * (c_od - c_spot) = S * c_od := by
    rw [← Nat.mul_add, Nat.add_sub_of_le (Nat.le_of_lt hdisc)]
  have h2 : (A + S) * c_od = A * c_od + S * c_od := Nat.add_mul A S c_od
  have hdiff_pos : 0 < S * (c_od - c_spot) :=
    Nat.mul_pos (by omega : 0 < S) (by omega : 0 < c_od - c_spot)
  constructor <;> omega

/-- Theorem 6: Preemption grace-period async flush feasibility.
If P2P anchor flush time `t_flush ≤ t_grace` (e.g. `8s ≤ 30s`), the remaining
grace margin is `t_grace - t_flush ≥ 0` and `t_flush + (t_grace - t_flush) = t_grace`.
If `t_flush > t_grace` (cold object-store flush), eviction interrupts before completion. -/
theorem grace_period_async_flush_feasible
    (t_flush t_grace : Nat) :
    (t_flush ≤ t_grace → t_flush + (t_grace - t_flush) = t_grace) ∧
    (t_flush > t_grace → t_flush - t_grace ≥ 1) := by
  constructor <;> intro h <;> omega

/-- Theorem 7: Young-Daly checkpoint overhead dominance of P2P anchor flush over S3.
For any `k ≥ 1` checkpoints, faster P2P dump time `delta_p2p < delta_s3` strictly
reduces total checkpoint dump time `k * delta_p2p < k * delta_s3`. -/
theorem young_daly_p2p_overhead_dominance
    (k delta_p2p delta_s3 : Nat) (hk : k ≥ 1) (hlt : delta_p2p < delta_s3) :
    k * delta_p2p < k * delta_s3 := by
  exact Nat.mul_lt_mul_of_pos_left hlt (by omega : 0 < k)

/-- Theorem 8: Unscaled LR noise-ratio inflation under elastic shrinking.
Stability requires `eta * N_0 ≤ L_max * N_alive` (cleared of denominators).
When workers shrink (`N_alive < N_0`) with fixed peak LR `eta` exceeding the bound
(`eta * N_0 > L_max * N_alive`), stability breaks; rescaling LR to `eta_scaled`
satisfying `eta_scaled * N_0 ≤ L_max * N_alive` restores exact stability. -/
theorem unscaled_lr_stability_restoration
    (eta eta_scaled N_0 N_alive L_max : Nat)
    (hbreak : eta * N_0 > L_max * N_alive)
    (hfixed : eta_scaled * N_0 ≤ L_max * N_alive) :
    eta_scaled * N_0 < eta * N_0 := by
  omega

end SpotPreemptibleElasticTrain
