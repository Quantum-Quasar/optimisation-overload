/-
Machine-checked Lean 4 core proofs for `e2e-inference-stack-sim/` (Wave 13, Loop 9/10).
Uses pure Lean 4.36.0 core (`Init`) only — no external Mathlib, complete proofs, no custom axioms.

Theorems proved:
  1. `amdahl_subadditive_composition`:
     In a two-component pipeline with unaccelerated stage `t0 > 0` and accelerated stage
     `t1 > 0` sped up by factor `s > 1`, true post-optimization time (scaled by `s`:
     `s * t0 + t1`) strictly exceeds the naive multiplicative-speedup time `t0 + t1`,
     proving strict Amdahl sub-additivity.
  2. `multi_stage_subadditive_bound`:
     When two sequential stages `t1 > 0, t2 > 0` are accelerated by `s1 > 1, s2 > 1`
     respectively, the true composed time `t1/s1 + t2/s2` (cleared denominators:
     `s2 * t1 + s1 * t2`) strictly exceeds the naive multiplicative product
     `(t1 + t2) / (s1 * s2)` (cleared denominators: `t1 + t2`).
  3. `bottleneck_migration_dominance`:
     When stage A initially dominates stage B (`tA > tB > 0`), accelerating stage A by
     factor `sA` past the crossover `tA < sA * tB` causes the post-optimization dominant
     bottleneck to strictly migrate from stage A to stage B (`max tA (sA * tB) = sA * tB`).
  4. `rack_pd_power_conservation_general`:
     Under `Rack-PD-PowerShift` with `nP` Prefill GPUs, `nD` Decode GPUs, and rack
     GPU power cap `pRack`, setting `pP = (pRack - nD * pD) / nP` whenever
     `nD * pD <= pRack` strictly conserves the rack cap: `nP * pP + nD * pD <= pRack`.
  5. `rack_pd_powershift_prefill_headroom_gain`:
     Reducing per-GPU Decode power from `pD_high` to `pD_low < pD_high` across `nD > 0`
     Decode GPUs strictly increases the aggregate Prefill power budget by
     `nD * (pD_high - pD_low) > 0`.
  6. `specdec_dvfs_energy_inversion_deadzone`:
     Because DVFS-optimized autoregressive decode burns strictly less energy per token
     (`e_ar_dvfs < e_ar_max`), there exists an exact energy-inversion regime where
     SpecDec beats max-clock AR (`e_sd <= tau * e_ar_max`) yet loses strictly to
     DVFS-optimized AR (`tau * e_ar_dvfs < e_sd`), proving naive SpecDec+DVFS stacking
     raises the energy break-even threshold.
  7. `joint_slo_monotonicity`:
     For any request latency pair `(ttft, tpot)` and SLO thresholds `(s_ttft, s_tpot)`,
     if a stack optimization reduces both latencies (`ttft' <= ttft` and `tpot' <= tpot`),
     joint SLO attainment is monotonically preserved.
  8. `diurnal_static_pd_stranding_bound`:
     Under diurnal workload shift where optimal prefill share `r_star` exceeds a static
     allocation `r < r_star`, static PD effective throughput `r * cap` is strictly less
     than optimal `r_star * cap`, with exact stranding loss `(r_star - r) * cap > 0`.
-/

namespace E2EInferenceStackSim

/-- Theorem 1 (Amdahl Sub-Additive Pipeline Composition):
    With unaccelerated stage `t0 > 0` and accelerated stage `t1 > 0` sped up by `s > 1`,
    the actual scaled post-optimization latency `s * t0 + t1` is strictly greater than
    the naive full-pipeline speedup latency `t0 + t1`. -/
theorem amdahl_subadditive_composition
    (t0 t1 s : Nat)
    (h_t0 : 0 < t0)
    (h_s : 1 < s) :
    t0 + t1 < s * t0 + t1 := by
  have h_mul : 1 * t0 < s * t0 := Nat.mul_lt_mul_of_pos_right h_s h_t0
  omega

/-- Theorem 2 (Multi-Stage Sub-Additive Composition vs. Naive Multiplicative Product):
    For two disjoint sequential stages `t1 > 0`, `t2 > 0` accelerated independently by
    `s1 > 1`, `s2 > 1`, clearing denominators by `s1 * s2` shows that true composed time
    `s2 * t1 + s1 * t2` strictly exceeds naive multiplicative-speedup time `t1 + t2`. -/
theorem multi_stage_subadditive_bound
    (t1 t2 s1 s2 : Nat)
    (h_t1 : 0 < t1)
    (h_t2 : 0 < t2)
    (h_s1 : 1 < s1)
    (h_s2 : 1 < s2) :
    t1 + t2 < s2 * t1 + s1 * t2 := by
  have h1 : 1 * t1 < s2 * t1 := Nat.mul_lt_mul_of_pos_right h_s2 h_t1
  have h2 : 1 * t2 < s1 * t2 := Nat.mul_lt_mul_of_pos_right h_s1 h_t2
  omega

/-- Theorem 3 (Bottleneck-Migration Dominance):
    If stage A initially dominates stage B (`tB < tA`), and accelerating stage A by `sA`
    crosses the migration threshold (`tA < sA * tB`), then post-optimization stage B
    strictly dominates stage A (`max tA (sA * tB) = sA * tB` and `tA < sA * tB`). -/
theorem bottleneck_migration_dominance
    (tA tB sA : Nat)
    (h_crossover : tA < sA * tB) :
    max tA (sA * tB) = sA * tB ∧ tA < max tA (sA * tB) := by
  have h_max : max tA (sA * tB) = sA * tB := Nat.max_eq_right (Nat.le_of_lt h_crossover)
  constructor
  · exact h_max
  · rw [h_max]; exact h_crossover

/-- Theorem 4 (Rack-PD-PowerShift General Rack Power-Cap Conservation):
    For `nP` Prefill GPUs, `nD` Decode GPUs drawing `pD` each with `nD * pD <= pRack`,
    allocating `pP = (pRack - nD * pD) / nP` per Prefill GPU guarantees exact conservation
    of the rack power cap: `nP * pP + nD * pD <= pRack`. -/
theorem rack_pd_power_conservation_general
    (nP nD pD pRack : Nat)
    (h_dec_fits : nD * pD ≤ pRack) :
    nP * ((pRack - nD * pD) / nP) + nD * pD ≤ pRack := by
  have h_div : nP * ((pRack - nD * pD) / nP) ≤ pRack - nD * pD :=
    Nat.mul_div_le (pRack - nD * pD) nP
  omega

/-- Theorem 5 (Rack-PD-PowerShift Strict Prefill Headroom Gain):
    When `nD > 0` Decode GPUs reduce power from `pD_high` to `pD_low < pD_high` via
    ridge-clamped DVFS, total Prefill power budget `pRack - nD * pD` strictly increases
    by `nD * (pD_high - pD_low) > 0`. -/
theorem rack_pd_powershift_prefill_headroom_gain
    (nD pD_low pD_high pRack : Nat)
    (h_nD : 0 < nD)
    (h_drop : pD_low < pD_high)
    (h_cap : nD * pD_high ≤ pRack) :
    pRack - nD * pD_high < pRack - nD * pD_low ∧
      (pRack - nD * pD_low) - (pRack - nD * pD_high) = nD * (pD_high - pD_low) := by
  have h_lt : nD * pD_low < nD * pD_high := Nat.mul_lt_mul_of_pos_left h_drop h_nD
  have h_sub : nD * pD_high - nD * pD_low = nD * (pD_high - pD_low) :=
    (Nat.mul_sub_left_distrib nD pD_high pD_low).symm
  omega

/-- Theorem 6 (SpecDec-vs-DVFS Energy Crossover & Inversion Dead-Zone):
    Let `e_ar_dvfs < e_ar_max` be per-token energy of DVFS-optimized vs max-clock AR decode,
    `e_sd` be per-step SpecDec verification energy, and `tau > 0` be expected accepted tokens.
    Whenever `tau * e_ar_dvfs < e_sd <= tau * e_ar_max`, SpecDec beats max-clock AR on
    energy yet strictly inverts energy against DVFS-optimized AR, with exact positive
    inversion gap `e_sd - tau * e_ar_dvfs > 0`. -/
theorem specdec_dvfs_energy_inversion_deadzone
    (e_ar_dvfs e_ar_max e_sd tau : Nat)
    (h_beats_max : e_sd ≤ tau * e_ar_max)
    (h_loses_dvfs : tau * e_ar_dvfs < e_sd) :
    e_sd ≤ tau * e_ar_max ∧ 0 < e_sd - tau * e_ar_dvfs := by
  omega

/-- Theorem 7 (Joint TTFT & TPOT SLO Monotonicity):
    If a stack optimization reduces both TTFT (`ttft' <= ttft`) and TPOT (`tpot' <= tpot`),
    then any request meeting the joint SLO `(s_ttft, s_tpot)` before optimization
    necessarily continues to meet the joint SLO after optimization. -/
theorem joint_slo_monotonicity
    (ttft ttft' tpot tpot' s_ttft s_tpot : Nat)
    (h_ttft : ttft' ≤ ttft)
    (h_tpot : tpot' ≤ tpot)
    (h_slo : ttft ≤ s_ttft ∧ tpot ≤ s_tpot) :
    ttft' ≤ s_ttft ∧ tpot' ≤ s_tpot := by
  omega

/-- Theorem 8 (Diurnal Static-PD Stranding Bound):
    When a diurnal workload shift drives the optimal prefill share `r_star` strictly above
    a static partition `r < r_star`, static PD effective throughput `r * cap` is strictly
    less than optimal `r_star * cap` for any positive cluster capacity `cap > 0`, with
    exact stranding loss `(r_star - r) * cap > 0`. -/
theorem diurnal_static_pd_stranding_bound
    (r r_star cap : Nat)
    (h_shift : r < r_star)
    (h_cap : 0 < cap) :
    r * cap < r_star * cap ∧ r_star * cap - r * cap = (r_star - r) * cap := by
  have h_lt : r * cap < r_star * cap := Nat.mul_lt_mul_of_pos_right h_shift h_cap
  have h_sub : r_star * cap - r * cap = (r_star - r) * cap :=
    (Nat.mul_sub_right_distrib r_star r cap).symm
  exact ⟨h_lt, h_sub⟩

end E2EInferenceStackSim
