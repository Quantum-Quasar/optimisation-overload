/-
  Formal Machine-Checked Proofs for `spot-preemptible-training-mdp` (Wave 22, Loop 5/7).
  Verified with pure Lean 4.36.0 core (`Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms).

  Theorems formalized:
  1. `async_drain_feasible_within_notice_window` & `async_drain_14s_feasible_30s_notice`:
     30s-notice async peer-drain feasibility invariant (`t_d2h + t_rdma + t_commit <= W_notice`)
     with strictly positive safety slack before SIGKILL.
  2. `sync_pfs_exceeds_30s_notice_infeasible` & `sync_pfs_wave_infeasible_concrete`:
     Synchronous PFS emergency dump infeasibility whenever `W_notice * B_pfs < n_evict * S_node`,
     verified concretely for 16-node wave (`2560 GB > 30s * 50 GB/s = 1500 GB`).
  3. `elastic_vs_static_survival_dominance`:
     For any cluster size `N >= 1` and per-node survival probability `p / D` (`0 < p < D`),
     elastic execution tolerating >= 1 preemption strictly dominates static fixed-rank
     survival (`p^N < p^N + N * p^(N-1) * (D - p)`).
  4. `static_world_size_survival_decay_monotone`:
     Static fixed-rank survival decays strictly monotonically with world size `N`:
     `p^(N + 1) < p^N * D` whenever `0 < p < D`.
  5. `multi_az_variance_reduction_exact` & `multi_az_4az_variance_reduction_concrete`:
     Equal allocation across `M >= 2` AZs with cross-AZ correlation `rho / D < 1` strictly
     reduces capacity variance (`sigma2 * (D + (M - 1) * rho) < M * sigma2 * D`), achieving
     `> 3.47x` reduction at `M = 4, rho = 5/100`.
  6. `multi_az_single_wave_survival_invariant` & `single_az_80pct_wave_breaches_nmin`:
     Balanced placement across `M >= 2` AZs survives an 80% single-AZ eviction wave above
     `N_min = N / 2`, whereas single-AZ (`M = 1`) collapses to `20% < 50%`.
  7. `multi_az_fan_in_drain_invariant` & `single_az_fan_in_saturates_3x`:
     For `M >= 2` AZs under an 80% single-AZ wave, `n_evict <= n_surv` (receiver NIC fan-in <= 1),
     whereas for `M = 1` AZ, `n_evict > 3 * n_surv` (fan-in > 3x, breaching 30s notice).
  8. `spot_plus_fallback_cost_per_goodput_dominance` & `spot_fallback_cost_dominance_concrete`:
     Exact cost-per-goodput (`$/useful-FLOP`) dominance of hybrid spot+fallback over pure
     on-demand, verified concretely for calibrated `> 2.9x` analytical / `> 3.0x` simulated savings.
  9. `bellman_fallback_deadline_feasibility_invariant`:
     Inductive one-step deadline-feasibility invariant for the Bellman On-Demand fallback guard:
     if `r <= N * (delta + 1)` and `n_active = N` whenever `r > n_spot * (delta + 1)`, then
     post-step remaining work satisfies `r - n_active <= N * delta`.
-/

namespace SpotPreemptibleTrainingMDP

/-! ## 1. 30s-Notice Async Peer-Drain Feasibility Invariant -/

/-- If pipelined D2H staging, peer RDMA drain, and commit fit within `W_notice`,
    then emergency drain completes before SIGKILL with exact slack `W_notice - total`. -/
theorem async_drain_feasible_within_notice_window
    (t_d2h t_rdma t_commit W_notice : Nat)
    (hFeas : t_d2h + t_rdma + t_commit ≤ W_notice) :
    (t_d2h + t_rdma + t_commit) + (W_notice - (t_d2h + t_rdma + t_commit)) = W_notice ∧
    t_d2h + t_rdma + t_commit ≤ W_notice := by
  omega

/-- Concrete calibrated 8xH100 node async cross-AZ peer-drain (in tenths of a second):
    `t_d2h_eff = 12` (1.2s overlapped), `t_rdma = 115` (11.5s), `t_commit = 15` (1.5s)
    => `142` (14.2s) strictly below `300` (30.0s cloud notice) with `15.8s` safety margin. -/
theorem async_drain_14s_feasible_30s_notice :
    12 + 115 + 15 < 300 ∧ 300 - (12 + 115 + 15) = 158 := by
  omega

/-! ## 2. Synchronous PFS 30s-Notice Window Infeasibility -/

/-- General PFS bandwidth wall: if total checkpoint bytes `n_evict * S_node` strictly
    exceed maximum PFS ingestion `W_notice * B_pfs` within the notice window, synchronous
    PFS dump cannot complete before SIGKILL (even with zero metadata contention). -/
theorem sync_pfs_exceeds_30s_notice_infeasible
    (n_evict S_node W_notice B_pfs : Nat)
    (hExceed : W_notice * B_pfs < n_evict * S_node) :
    ∀ t_pfs : Nat, t_pfs * B_pfs ≥ n_evict * S_node → W_notice < t_pfs := by
  intro t_pfs hDone
  by_cases hle : t_pfs ≤ W_notice
  · have hmul : t_pfs * B_pfs ≤ W_notice * B_pfs := Nat.mul_le_mul_right B_pfs hle
    omega
  · omega

/-- Concrete 16-node wave (`16 * 160 GB = 2560 GB`) vs `30s * 50 GB/s = 1500 GB`:
    synchronous PFS strictly exceeds the 30s notice window (takes `>= 52s` even before
    metadata lock contention, and `~84.8s` with log2 contention). -/
theorem sync_pfs_wave_infeasible_concrete :
    30 * 50 < 16 * 160 ∧ 51 * 50 < 16 * 160 := by
  omega

/-! ## 3. Elastic vs. Static Fixed-Rank Survival Probability Dominance -/

/-- Helper: positive base raised to any natural power is positive. -/
private theorem nat_pow_pos (p : Nat) (hp : 0 < p) : ∀ n : Nat, 0 < p ^ n
  | 0 => by simp
  | n + 1 => by
      have ih := nat_pow_pos p hp n
      have hmul : 0 < p ^ n * p := Nat.mul_pos ih hp
      simpa [Nat.pow_succ] using hmul

/-- Exact survival dominance (cleared-denominator integer form, scaled by `D^N`):
    Static fixed-rank survival is `p^N`; elastic survival tolerating at least 1 node loss
    is at least `p^N + N * p^(N-1) * (D - p)`. For any `N >= 1` and `0 < p < D`,
    elastic survival strictly dominates static survival. -/
theorem elastic_vs_static_survival_dominance
    (N p D : Nat)
    (hN : 1 ≤ N)
    (hp : 0 < p)
    (hpD : p < D) :
    p ^ N < p ^ N + N * p ^ (N - 1) * (D - p) := by
  have hpow : 0 < p ^ (N - 1) := nat_pow_pos p hp (N - 1)
  have hdiff : 0 < D - p := by omega
  have h1 : 0 < N * p ^ (N - 1) := Nat.mul_pos (by omega) hpow
  have h2 : 0 < N * p ^ (N - 1) * (D - p) := Nat.mul_pos h1 hdiff
  omega

/-! ## 4. Monotone Exponential Decay of Static Fixed-Rank Survival -/

/-- For any per-node survival probability `p / D` (`0 < p < D`), adding one node to a
    static fixed-rank job strictly reduces survival probability:
    `p^(N+1) / D^(N+1) < p^N / D^N`, i.e., `p^(N+1) < p^N * D`. -/
theorem static_world_size_survival_decay_monotone
    (N p D : Nat)
    (hp : 0 < p)
    (hpD : p < D) :
    p ^ (N + 1) < p ^ N * D := by
  have hpow : 0 < p ^ N := nat_pow_pos p hp N
  have hlt : p ^ N * p < p ^ N * D := Nat.mul_lt_mul_of_pos_left hpD hpow
  simpa [Nat.pow_succ] using hlt

/-! ## 5. Multi-AZ Correlated-Eviction Variance Reduction -/

/-- Exact cleared-denominator multi-AZ variance reduction:
    Single-AZ variance (scaled by `D`) is `sigma2 * D`.
    Equal M-AZ variance (scaled by `M * D`) is `sigma2 * (D + (M - 1) * rho)`.
    For any `M >= 2`, `sigma2 > 0`, and cross-AZ correlation `rho < D`,
    multi-AZ variance is strictly smaller than single-AZ variance. -/
theorem multi_az_variance_reduction_exact
    (M sigma2 rho D : Nat)
    (hM : 2 ≤ M)
    (hsig : 0 < sigma2)
    (hrho : rho < D) :
    sigma2 * (D + (M - 1) * rho) < M * (sigma2 * D) := by
  have hlt1 : (M - 1) * rho < (M - 1) * D := Nat.mul_lt_mul_of_pos_left hrho (by omega)
  have hsum : D + (M - 1) * rho < D + (M - 1) * D := by omega
  have hMD : D + (M - 1) * D = M * D := by
    calc D + (M - 1) * D = 1 * D + (M - 1) * D := by rw [Nat.one_mul]
      _ = (1 + (M - 1)) * D := by rw [← Nat.add_mul]
      _ = M * D := by
          have hm : 1 + (M - 1) = M := by omega
          rw [hm]
  rw [hMD] at hsum
  have hfin : sigma2 * (D + (M - 1) * rho) < sigma2 * (M * D) :=
    Nat.mul_lt_mul_of_pos_left hsum hsig
  have hcomm : sigma2 * (M * D) = M * (sigma2 * D) := by
    rw [← Nat.mul_assoc, Nat.mul_comm sigma2 M, Nat.mul_assoc]
  rw [hcomm] at hfin
  exact hfin

/-- Concrete calibrated 4-AZ variance reduction (`M = 4`, `rho / D = 5 / 100`):
    `Var_multi / Var_single = 115 / 400`, giving `> 3.47x` variance reduction
    (`347 * 115 < 100 * 400`). -/
theorem multi_az_4az_variance_reduction_concrete :
    347 * (100 + (4 - 1) * 5) < 100 * (4 * 100) := by
  omega

/-! ## 6. Multi-AZ Single-Wave Survival vs. Single-AZ Collapse Below N_min -/

/-- Balanced placement across `M >= 2` AZs (`N = M * k` nodes, `k` per AZ) survives an
    80% single-AZ eviction wave (losing `q <= k` nodes, specifically `5 * q <= 4 * k`)
    strictly above the `50%` elastic minimum `N_min = N / 2` (`2 * (M * k - q) > M * k`). -/
theorem multi_az_single_wave_survival_invariant
    (M k q : Nat)
    (hM : 2 ≤ M)
    (hk : 1 ≤ k)
    (hq : 5 * q ≤ 4 * k) :
    M * k < 2 * (M * k - q) := by
  have hMk : 2 * k ≤ M * k := Nat.mul_le_mul_right k hM
  omega

/-- Single-AZ (`M = 1`) under an 80% simultaneous eviction wave (`5 * q = 4 * N`)
    collapses to `20%` surviving capacity, strictly below the `50%` elastic floor `N_min`. -/
theorem single_az_80pct_wave_breaches_nmin
    (N q : Nat)
    (hN : 5 ≤ N)
    (h80 : 5 * q = 4 * N) :
    2 * (N - q) < N := by
  omega

/-! ## 7. Receiver NIC Fan-In Invariant Under 80% Single-AZ Wave -/

/-- Under `M >= 2` AZs (`N = M * k`) and an 80% single-AZ wave (`q <= k`), evicted nodes
    never exceed surviving nodes (`q <= M * k - q`), keeping peer-drain fan-in `<= 1`. -/
theorem multi_az_fan_in_drain_invariant
    (M k q : Nat)
    (hM : 2 ≤ M)
    (hq : q ≤ k) :
    q ≤ M * k - q := by
  have h2k : 2 * k ≤ M * k := Nat.mul_le_mul_right k hM
  omega

/-- Under `M = 1` AZ (`5 * q = 4 * N`), evicted nodes strictly exceed `3x` survivors
    (`q > 3 * (N - q)`), saturating receiver NICs past the 30s notice window. -/
theorem single_az_fan_in_saturates_3x
    (N q : Nat)
    (hN : 5 ≤ N)
    (h80 : 5 * q = 4 * N) :
    3 * (N - q) < q := by
  omega

/-! ## 8. Spot + On-Demand Fallback Cost-per-Goodput Dominance Over Pure On-Demand -/

/-- Exact cleared-denominator cost-per-goodput (`$/useful-FLOP`) dominance:
    Hybrid price (scaled by `D`) is `p_hyb = f_spot * p_spot + (D - f_spot) * p_od`.
    Whenever `p_hyb * g_od < p_od * D * g_hyb`, hybrid spot+fallback strictly dominates
    pure On-Demand in `$/useful-FLOP`. -/
theorem spot_plus_fallback_cost_per_goodput_dominance
    (p_spot p_od f_spot D g_hyb g_od : Nat)
    (hDom : (f_spot * p_spot + (D - f_spot) * p_od) * g_od < p_od * D * g_hyb) :
    (f_spot * p_spot + (D - f_spot) * p_od) * g_od < (D * p_od) * g_hyb := by
  have hcomm : p_od * D = D * p_od := Nat.mul_comm p_od D
  rw [← hcomm]
  exact hDom

/-- Concrete calibrated dominance from analytical & Monte Carlo benchmarks:
    (a) Blended-rate model (`70%` discount, `97.1%` spot, `95.0%` vs `99.8%` goodput):
        strictly `> 2.9x` cheaper (`29 * p_hyb * g_od < 10 * p_od * D * g_hyb`).
    (b) Simulated `$/useful-GPU-hr` (`$1.148` vs `$3.508` in millidollars):
        strictly `> 3.0x` cheaper (`3 * 1148 < 3508`). -/
theorem spot_fallback_cost_dominance_concrete :
    29 * ((971 * 105 + (1000 - 971) * 350) * 998) < 10 * ((350 * 1000) * 950) ∧
    3 * 1148 < 3508 := by
  decide

/-! ## 9. Bellman Fallback Inductive Deadline-Feasibility Invariant -/

/-- One-step inductive deadline-feasibility invariant for `CorrelatedSpot-MDP-Elastic`:
    If remaining work `r` is feasible within `delta + 1` steps at full cluster rate `N`
    (`r <= N * (delta + 1)`), and the fallback controller selects `n_active` such that:
      - `n_active = N` whenever `r > n_spot * (delta + 1)` (tops up with `N - n_spot` OD nodes),
      - otherwise `n_active = n_spot` (pure spot suffices because `r <= n_spot * (delta + 1)`),
    then post-step remaining work `r - n_active` satisfies `r - n_active <= N * delta`,
    preserving deadline feasibility inductively to `r = 0` at `delta = 0`. -/
theorem bellman_fallback_deadline_feasibility_invariant
    (r N delta n_spot : Nat)
    (hSpotLe : n_spot ≤ N)
    (hFeas : r ≤ N * (delta + 1)) :
    (if r > n_spot * (delta + 1) then r - N else r - n_spot) ≤ N * delta := by
  split
  · have hmul : N * (delta + 1) = N * delta + N := Nat.mul_succ N delta
    omega
  · rename_i hNotGt
    have hrSpot : r ≤ n_spot * (delta + 1) := by omega
    have hmulSpot : n_spot * (delta + 1) = n_spot * delta + n_spot := Nat.mul_succ n_spot delta
    have hLeDelta : n_spot * delta ≤ N * delta := Nat.mul_le_mul_right delta hSpotLe
    omega

end SpotPreemptibleTrainingMDP
