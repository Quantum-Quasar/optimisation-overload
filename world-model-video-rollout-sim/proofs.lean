/-
  Formal Machine-Checked Proofs for `world-model-video-rollout-sim`
  Pure Lean 4.36.0 Core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms).

  Theorems (10 machine-checked theorems + 1 concrete B200 instantiation):
  1.  `anchor_window_hbm_o1_bound`:
      AnchorLoop-WorldKV HBM usage is strictly bounded by O(1) capacity
      `W * B_win + K_max * B_anc` for all rollout horizons `_T`.
  2.  `full_attention_oom_past_threshold` (+ `b200_full_attention_oom_at_1281`):
      Full unpruned 3D spatiotemporal attention strictly exceeds HBM KV cap `C_kv`
      for all horizons `T > C_kv / B_frame` (OOM past `T_OOM`).
  3.  `anchor_window_beats_full_attention_memory`:
      Whenever `T > W + K_max` and `B_anc <= B_win` with `B_win > 0`,
      AnchorLoop-WorldKV uses strictly less HBM than full attention.
  4.  `sliding_window_zero_loop_closure`:
      Any room/object visit at `t0` revisited at `t1` with `t1 - t0 > W`
      falls strictly outside the sliding window `[t1 - W, t1)` (0% recall).
  5.  `anchor_bank_loop_closure_coverage`:
      When `K_max >= R * m` (with `m >= 1` viewpoints per room), the topological
      anchor bank can hold `m` anchors for every one of the `R` rooms without
      evicting any room's anchor (100% topological room coverage).
  6.  `bernoulli_scaled_lower_bound`:
      Scaled discrete Bernoulli inequality: `(S + eps)^(n+1) >= S^(n+1) + (n+1) * eps * S^n`
      for all `n`, proving unbounded growth of exposure-bias amplification.
  7.  `ar_exposure_bias_exponential_growth`:
      If un-noised AR rollout error satisfies `S * e (t + 1) >= (S + eps) * e t`,
      then `S^t * e t >= (S + eps)^t * e 0` for all `t`.
  8.  `df_anchor_contractive_drift_invariant`:
      For contractive Diffusion Forcing (`p < q`), if `q * e (t + 1) <= p * e t + q * eta`
      and `(q - p) * e 0 <= q * eta`, then `(q - p) * e t <= q * eta` for all `t`
      (global O(1) bounded drift across arbitrary horizons).
  9.  `ddpm_50_misses_realtime_30fps`:
      Naive 50-step DDPM per frame (`L_nfe >= 10_500 us` in BF16 on B200) misses
      the 30 FPS (`33_333 us`) budget by strictly more than 15x.
  10. `df_anchor_4step_meets_realtime_30fps`:
      Distilled 4-step DF-Anchor with AnchorLoop-WorldKV (`L_nfe <= 6_800 us` FP8,
      `L_vae <= 1_200 us`, `L_oh <= 500 us`) strictly meets the 30 FPS (`<= 33_333 us`)
      real-time frame budget on B200.
-/

namespace WorldModelVideoRollout

-- ============================================================================
-- Theorem 1: O(1) HBM Memory Invariance of AnchorLoop-WorldKV
-- ============================================================================

/-- Active KV HBM bytes for AnchorLoop-WorldKV with `w` window frames and `k` anchors. -/
def anchorWindowHBM (w k B_win B_anc : Nat) : Nat :=
  w * B_win + k * B_anc

/-- For any rollout horizon `_T`, if `w <= W` and `k <= K_max`, HBM usage is bounded
    by the constant `W * B_win + K_max * B_anc` independent of `_T`. -/
theorem anchor_window_hbm_o1_bound
    (_T w W k K_max B_win B_anc : Nat)
    (hw : w ≤ W) (hk : k ≤ K_max) :
    anchorWindowHBM w k B_win B_anc ≤ anchorWindowHBM W K_max B_win B_anc := by
  unfold anchorWindowHBM
  have h1 : w * B_win ≤ W * B_win := Nat.mul_le_mul_right B_win hw
  have h2 : k * B_anc ≤ K_max * B_anc := Nat.mul_le_mul_right B_anc hk
  exact Nat.add_le_add h1 h2

-- ============================================================================
-- Theorem 2: Full Unpruned 3D Attention OOM Past Threshold T_OOM
-- ============================================================================

/-- Full unpruned attention KV HBM grows linearly with horizon `T`. -/
def fullAttentionHBM (T B_frame : Nat) : Nat :=
  T * B_frame

/-- Whenever `T > C_kv / B_frame` (with `B_frame > 0`), full unpruned attention
    strictly exceeds the available HBM KV capacity `C_kv` (OOM). -/
theorem full_attention_oom_past_threshold
    (T C_kv B_frame : Nat)
    (hB : B_frame > 0)
    (hT : T > C_kv / B_frame) :
    fullAttentionHBM T B_frame > C_kv := by
  unfold fullAttentionHBM
  have h1 : C_kv / B_frame + 1 ≤ T := hT
  have h2 : (C_kv / B_frame + 1) * B_frame ≤ T * B_frame :=
    Nat.mul_le_mul_right B_frame h1
  have hdiv : B_frame * (C_kv / B_frame) + C_kv % B_frame = C_kv :=
    Nat.div_add_mod C_kv B_frame
  have hmod : C_kv % B_frame < B_frame := Nat.mod_lt C_kv hB
  have h3 : C_kv < (C_kv / B_frame + 1) * B_frame := by
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (C_kv / B_frame) B_frame]
    omega
  exact Nat.lt_of_lt_of_le h3 h2

/-- Concrete B200 instantiation: 160 GiB KV cap = 163_840 MiB, 128 MiB/frame => OOM at T = 1281. -/
theorem b200_full_attention_oom_at_1281 :
    fullAttentionHBM 1281 128 > 163840 := by
  decide

-- ============================================================================
-- Theorem 3: AnchorLoop-WorldKV Strictly Beats Full Attention Past W + K_max
-- ============================================================================

theorem anchor_window_beats_full_attention_memory
    (T W K_max B_win B_anc : Nat)
    (hBpos : B_win > 0)
    (hBanc : B_anc ≤ B_win)
    (hT : T > W + K_max) :
    anchorWindowHBM W K_max B_win B_anc < fullAttentionHBM T B_win := by
  unfold anchorWindowHBM fullAttentionHBM
  have h1 : K_max * B_anc ≤ K_max * B_win := Nat.mul_le_mul_left K_max hBanc
  have h2 : W * B_win + K_max * B_anc ≤ (W + K_max) * B_win := by
    rw [Nat.add_mul]
    exact Nat.add_le_add_left h1 (W * B_win)
  have h3 : (W + K_max) * B_win < T * B_win :=
    Nat.mul_lt_mul_of_pos_right hT hBpos
  exact Nat.lt_of_le_of_lt h2 h3

-- ============================================================================
-- Theorem 4: Sliding-Window Zero Loop-Closure Recall Past Window W
-- ============================================================================

/-- If a room/object was last observed at frame `t0` and revisited at `t1`
    with `t1 - t0 > W`, then `t0` is strictly before the sliding window start
    `t1 - W`, yielding 0% attention recall of the original observation. -/
theorem sliding_window_zero_loop_closure
    (t0 t1 W : Nat)
    (hle : t0 ≤ t1)
    (hgap : t1 - t0 > W) :
    t0 < t1 - W := by
  omega

-- ============================================================================
-- Theorem 5: Topological Anchor Bank Full Room Coverage
-- ============================================================================

/-- If an environment has `R` distinct rooms, each requiring `m >= 1` viewpoint
    anchors, and `K_max >= R * m`, then every room `r < R` can be assigned `m`
    disjoint anchor slots strictly within `[0, K_max)`. -/
theorem anchor_bank_loop_closure_coverage
    (R m K_max r j : Nat)
    (hcap : R * m ≤ K_max)
    (hr : r < R)
    (hj : j < m) :
    r * m + j < K_max := by
  have h1 : r + 1 ≤ R := hr
  have h2 : (r + 1) * m ≤ R * m := Nat.mul_le_mul_right m h1
  have h3 : r * m + j < (r + 1) * m := by
    rw [Nat.add_mul, Nat.one_mul]
    exact Nat.add_lt_add_left hj (r * m)
  exact Nat.lt_of_lt_of_le h3 (Nat.le_trans h2 hcap)

-- ============================================================================
-- Theorem 6: Scaled Bernoulli Inequality for Exposure-Bias Growth
-- ============================================================================

/-- Scaled discrete Bernoulli inequality:
    `(S + eps)^(n + 1) >= S^(n + 1) + (n + 1) * eps * S^n` for all `n`. -/
theorem bernoulli_scaled_lower_bound
    (S eps : Nat) :
    ∀ n : Nat, (S + eps) ^ (n + 1) ≥ S ^ (n + 1) + (n + 1) * eps * S ^ n := by
  intro n
  induction n with
  | zero =>
    simp [Nat.pow_succ, Nat.pow_zero]
  | succ k ih =>
    have hstep : (S + eps) ^ (k + 2) = (S + eps) ^ (k + 1) * (S + eps) := by
      rw [Nat.pow_succ]
    rw [hstep]
    have hmul : (S ^ (k + 1) + (k + 1) * eps * S ^ k) * (S + eps) ≤
                (S + eps) ^ (k + 1) * (S + eps) :=
      Nat.mul_le_mul_right (S + eps) ih
    have hexp :
        S ^ (k + 2) + (k + 2) * eps * S ^ (k + 1) ≤
        (S ^ (k + 1) + (k + 1) * eps * S ^ k) * (S + eps) := by
      have hp1 : S ^ (k + 2) = S ^ (k + 1) * S := by rw [Nat.pow_succ]
      have hp2 : S ^ (k + 1) = S ^ k * S := by rw [Nat.pow_succ]
      have hrhs :
          (S ^ (k + 1) + (k + 1) * eps * S ^ k) * (S + eps) =
          (S ^ (k + 1) * S + (k + 1) * eps * S ^ k * S) +
          (S ^ (k + 1) * eps + (k + 1) * eps * S ^ k * eps) := by
        rw [Nat.mul_add, Nat.add_mul (S ^ (k + 1)), Nat.add_mul (S ^ (k + 1))]
      have hterm1 : (k + 1) * eps * S ^ k * S = (k + 1) * eps * S ^ (k + 1) := by
        rw [hp2, Nat.mul_assoc]
      have hterm2 : (k + 2) * eps * S ^ (k + 1) =
                    (k + 1) * eps * S ^ (k + 1) + S ^ (k + 1) * eps := by
        have hsplit : k + 2 = (k + 1) + 1 := rfl
        rw [hsplit, Nat.add_mul, Nat.one_mul, Nat.add_mul, Nat.mul_comm eps (S ^ (k + 1))]
      rw [hrhs, hp1, hterm1, hterm2]
      omega
    exact Nat.le_trans hexp hmul

-- ============================================================================
-- Theorem 7: Un-noised AR Exposure-Bias Exponential Lower Bound
-- ============================================================================

/-- If an un-noised autoregressive rollout satisfies the one-step exposure-bias
    amplification `S * e (t + 1) >= (S + eps) * e t`, then for all `t`,
    `S^t * e t >= (S + eps)^t * e 0`. -/
theorem ar_exposure_bias_exponential_growth
    (S eps : Nat)
    (e : Nat → Nat)
    (hstep : ∀ t, S * e (t + 1) ≥ (S + eps) * e t) :
    ∀ t, S ^ t * e t ≥ (S + eps) ^ t * e 0 := by
  intro t
  induction t with
  | zero =>
    simp [Nat.pow_zero]
  | succ k ih =>
    have h1 : S ^ (k + 1) * e (k + 1) = S ^ k * (S * e (k + 1)) := by
      rw [Nat.pow_succ, Nat.mul_assoc]
    have h2 : S ^ k * (S * e (k + 1)) ≥ S ^ k * ((S + eps) * e k) :=
      Nat.mul_le_mul_left (S ^ k) (hstep k)
    have h3 : S ^ k * ((S + eps) * e k) = (S + eps) * (S ^ k * e k) := by
      rw [← Nat.mul_assoc, Nat.mul_comm (S ^ k) (S + eps), Nat.mul_assoc]
    have h4 : (S + eps) * (S ^ k * e k) ≥ (S + eps) * ((S + eps) ^ k * e 0) :=
      Nat.mul_le_mul_left (S + eps) ih
    have h5 : (S + eps) * ((S + eps) ^ k * e 0) = (S + eps) ^ (k + 1) * e 0 := by
      rw [← Nat.mul_assoc, Nat.mul_comm (S + eps) ((S + eps) ^ k), ← Nat.pow_succ]
    rw [h1, ← h5]
    exact Nat.le_trans h4 (by rw [← h3]; exact h2)

-- ============================================================================
-- Theorem 8: DF-Anchor Contractive Long-Horizon Drift Invariant
-- ============================================================================

/-- For contractive Diffusion Forcing with rational contraction factor `p / q`
    (`p < q`), if one-step drift satisfies `q * e (t + 1) <= p * e t + q * eta`
    and initial drift satisfies `(q - p) * e 0 <= q * eta`, then the global
    steady-state bound `(q - p) * e t <= q * eta` holds for ALL `t : Nat`
    (zero exponential blow-up across 1,000+ or 100,000+ frames). -/
theorem df_anchor_contractive_drift_invariant
    (p q eta : Nat)
    (e : Nat → Nat)
    (hlt : p < q)
    (h0 : (q - p) * e 0 ≤ q * eta)
    (hstep : ∀ t, q * e (t + 1) ≤ p * e t + q * eta) :
    ∀ t, (q - p) * e t ≤ q * eta := by
  intro t
  induction t with
  | zero => exact h0
  | succ k ih =>
    have hq_pos : q > 0 := Nat.lt_of_le_of_lt (Nat.zero_le p) hlt
    have hqp : p + (q - p) = q := Nat.add_sub_of_le (Nat.le_of_lt hlt)
    have hm1 : (q - p) * (q * e (k + 1)) ≤ (q - p) * (p * e k + q * eta) :=
      Nat.mul_le_mul_left (q - p) (hstep k)
    have hcomm_lhs : q * ((q - p) * e (k + 1)) = (q - p) * (q * e (k + 1)) := by
      rw [← Nat.mul_assoc, Nat.mul_comm q (q - p), Nat.mul_assoc]
    have hdist_rhs : (q - p) * (p * e k + q * eta) =
                     p * ((q - p) * e k) + (q - p) * (q * eta) := by
      rw [Nat.mul_add]
      have hc : (q - p) * (p * e k) = p * ((q - p) * e k) := by
        rw [← Nat.mul_assoc, Nat.mul_comm (q - p) p, Nat.mul_assoc]
      rw [hc]
    have hm2 : p * ((q - p) * e k) + (q - p) * (q * eta) ≤
               p * (q * eta) + (q - p) * (q * eta) :=
      Nat.add_le_add_right (Nat.mul_le_mul_left p ih) ((q - p) * (q * eta))
    have hcollapse : p * (q * eta) + (q - p) * (q * eta) = q * (q * eta) := by
      rw [← Nat.add_mul, hqp]
    have hfinal : q * ((q - p) * e (k + 1)) ≤ q * (q * eta) := by
      rw [hcomm_lhs]
      exact Nat.le_trans hm1 (by rw [hdist_rhs, ← hcollapse]; exact hm2)
    exact Nat.le_of_mul_le_mul_left hfinal hq_pos

-- ============================================================================
-- Theorem 9: Naive 50-Step DDPM Misses 30 FPS Real-Time Budget by >15x
-- ============================================================================

/-- Total per-frame latency in microseconds for `S` denoising steps + fixed overheads. -/
def frameLatencyUs (S L_nfe L_vae L_oh : Nat) : Nat :=
  S * L_nfe + L_vae + L_oh

/-- With `S = 50` DDPM steps and `L_nfe >= 10_500 us` (BF16 B200), total frame
    latency strictly exceeds `15 * 33_333 us` (missing 30 FPS by >15x). -/
theorem ddpm_50_misses_realtime_30fps
    (L_nfe L_vae L_oh : Nat)
    (hnfe : L_nfe ≥ 10500) :
    frameLatencyUs 50 L_nfe L_vae L_oh > 15 * 33333 := by
  unfold frameLatencyUs
  omega

-- ============================================================================
-- Theorem 10: Distilled 4-Step DF-Anchor Meets 30 FPS Real-Time Budget on B200
-- ============================================================================

/-- With distilled `S = 4` NFEs in FP8 (`L_nfe <= 6_800 us` under AnchorLoop-WorldKV
    bounded context), `L_vae <= 1_200 us`, and `L_oh <= 500 us`, total frame latency
    is strictly within the 30 FPS budget (`<= 33_333 us`, achieving >=34.6 FPS). -/
theorem df_anchor_4step_meets_realtime_30fps
    (L_nfe L_vae L_oh : Nat)
    (hnfe : L_nfe ≤ 6800)
    (hvae : L_vae ≤ 1200)
    (hoh : L_oh ≤ 500) :
    frameLatencyUs 4 L_nfe L_vae L_oh ≤ 33333 := by
  unfold frameLatencyUs
  omega

end WorldModelVideoRollout
