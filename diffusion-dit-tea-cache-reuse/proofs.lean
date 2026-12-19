/-
Machine-checked Lean 4 core (`Init`) proofs for `diffusion-dit-tea-cache-reuse` (Wave 29).
Pure Lean 4 Init only (no external libraries, no admitted goals, no custom axioms).

Formalizes:
1. Cumulative L1/L2 cache error triangle bound across skipped steps (`cumulative_cache_error_triangle_bound`)
2. Speedup ratio conservation and strict monotonicity in skipped steps (`speedup_ratio_conservation_monotonicity`)
3. Reset-on-threshold error ceiling invariant (`reset_on_threshold_error_ceiling`)
4. Strict dominance over fixed-interval caching under non-uniform ODE curvature (`non_uniform_curvature_dominance`)
5. CFG-scale error amplification bound (`cfg_scale_error_amplification_bound`)
6. Aggressive threshold quality-budget violation (`aggressive_threshold_error_blowup`)
7. Endpoint pinning exactness and minimum executed step floor (`endpoint_pinning_step_floor`)
8. End-to-end cached latency speedup threshold (`end_to_end_cache_speedup_threshold`)
9. Non-negative polynomial delta-estimator monotonicity (`poly_estimator_monotone`)
-/

namespace DiffusionDiTTeaCacheReuse

/-- Helper: sum of a list of natural numbers (e.g., per-step L1/L2 residual drifts). -/
def sumList : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumList xs

/-- Helper: polynomial rescaler `a2 * x^2 + a1 * x + a0` for timestep-embedding deltas. -/
def evalPoly2 (a2 a1 a0 x : Nat) : Nat :=
  a2 * (x * x) + a1 * x + a0

/-- Helper: TeaCache-DiTBound single-step accumulator transition.
If `acc + d < tau`, skip DiT compute and accumulate `acc + d`;
otherwise execute full DiT compute and reset accumulator to `0`. -/
def nextAccum (acc d tau : Nat) : Nat :=
  if acc + d < tau then acc + d else 0

/-- Theorem 1: Cumulative L1/L2 cache error triangle bound.
If each per-step residual drift in a contiguous cached run `drifts` is bounded by `eps_step`,
then the cumulative triangle-inequality error `sumList drifts` is bounded by
`drifts.length * eps_step`. -/
theorem cumulative_cache_error_triangle_bound
    (drifts : List Nat) (eps_step : Nat)
    (hbound : ∀ d ∈ drifts, d ≤ eps_step) :
    sumList drifts ≤ drifts.length * eps_step := by
  induction drifts with
  | nil => simp [sumList]
  | cons hd tl ih =>
    simp only [sumList, List.length]
    have hhd : hd ≤ eps_step := hbound hd (List.Mem.head tl)
    have htl : sumList tl ≤ tl.length * eps_step :=
      ih (fun d hm => hbound d (List.Mem.tail hd hm))
    have hmul : (tl.length + 1) * eps_step = tl.length * eps_step + eps_step :=
      Nat.succ_mul tl.length eps_step
    omega

/-- Theorem 2: Speedup ratio `T / (T - K_skip)` conservation and strict monotonicity.
For `T` total denoising steps and skipped steps `K1 < K2 < T`:
1. Conservation: `(T - K1) + K1 = T`.
2. Strict speedup over full `T`-step denoising whenever `K1 ≥ 1`: `T - K1 < T`.
3. Strict monotonicity: skipping more steps strictly reduces executed steps (`T - K2 < T - K1`). -/
theorem speedup_ratio_conservation_monotonicity
    (T K1 K2 : Nat)
    (hK1 : K1 ≥ 1)
    (hlt : K1 < K2)
    (hK2 : K2 < T) :
    (T - K1) + K1 = T ∧
    T - K1 < T ∧
    T - K2 < T - K1 := by
  refine ⟨?_, ?_, ?_⟩ <;> omega

/-- Theorem 3: Reset-on-threshold error ceiling invariant (`TeaCache-DiTBound`).
For any positive error budget `tau ≥ 1`, any current accumulator `acc`, and any step delta `d`,
the gated transition `nextAccum acc d tau` is strictly below `tau` (`nextAccum acc d tau < tau`),
and whenever `acc + d ≥ tau` it forces a full reset to `0`. -/
theorem reset_on_threshold_error_ceiling
    (acc d tau : Nat) (htau : tau ≥ 1) :
    nextAccum acc d tau < tau ∧
    (acc + d ≥ tau → nextAccum acc d tau = 0) := by
  unfold nextAccum
  split
  · rename_i hlt
    constructor
    · exact hlt
    · intro hge; omega
  · rename_i hnot
    constructor
    · omega
    · intro _; rfl

/-- Theorem 4: Strict dominance over fixed-interval caching under non-uniform ODE curvature.
Suppose both policies skip the exact same number of steps `K = K_hi + K_lo` (identical speedup),
where adaptive `TeaCache-DiTBound` skips `K` flat middle-regime steps of curvature error `c_lo`,
while fixed-interval caching skips `K_hi ≥ 1` high-curvature boundary steps (`c_hi > c_lo`) and
`K_lo` low-curvature steps. Then adaptive caching incurs strictly smaller total error:
`(K_hi + K_lo) * c_lo < K_hi * c_hi + K_lo * c_lo`. -/
theorem non_uniform_curvature_dominance
    (K_hi K_lo c_lo c_hi : Nat)
    (hKhi : K_hi ≥ 1)
    (hcurv : c_lo < c_hi) :
    (K_hi + K_lo) * c_lo < K_hi * c_hi + K_lo * c_lo := by
  have h1 : (K_hi + K_lo) * c_lo = K_hi * c_lo + K_lo * c_lo := Nat.add_mul K_hi K_lo c_lo
  have h2 : K_hi * c_lo < K_hi * c_hi := Nat.mul_lt_mul_of_pos_left hcurv (by omega)
  omega

/-- Theorem 5: CFG-scale error amplification bound.
Under Classifier-Free Guidance `v_cfg = v_uncond + w * (v_cond - v_uncond)` with integer
guidance scale `w ≥ 1`, a cache residual error `e_u` on the unconditional branch and `e_d`
on the conditional-minus-unconditional direction amplifies total velocity error to
`e_u + w * e_d`. Higher guidance `w1 < w2` strictly amplifies cache error whenever `e_d ≥ 1`. -/
theorem cfg_scale_error_amplification_bound
    (w1 w2 e_u e_d : Nat)
    (hw : w1 < w2)
    (hed : e_d ≥ 1) :
    e_u + w1 * e_d < e_u + w2 * e_d := by
  have hmul : w1 * e_d < w2 * e_d := Nat.mul_lt_mul_of_pos_right hw (by omega)
  omega

/-- Theorem 6: Aggressive threshold quality-budget violation (graveyard theorem).
If a naive aggressive threshold `tau` exceeds the safe quality ceiling `E_safe`, then any
accumulated step error `e` in the window `E_safe < e < tau` is NOT reset (`nextAccum 0 e tau = e`)
and directly breaches the quality ceiling `nextAccum 0 e tau > E_safe`. -/
theorem aggressive_threshold_error_blowup
    (E_safe e tau : Nat)
    (hbreach : E_safe < e)
    (hskip : e < tau) :
    nextAccum 0 e tau = e ∧ nextAccum 0 e tau > E_safe := by
  unfold nextAccum
  simp only [Nat.zero_add]
  simp [hskip, hbreach]

/-- Theorem 7: Endpoint pinning exactness and executed-step lower bound.
Pinning the first (`t = 0`) and last (`t = T - 1`) denoising steps forces at least `2`
executed DiT evaluations (`K_skip ≤ T - 2 → T - K_skip ≥ 2`), ensuring zero error at
initial structure formation and final high-frequency refinement. -/
theorem endpoint_pinning_step_floor
    (T K_skip : Nat)
    (hT : T ≥ 2)
    (hskip : K_skip ≤ T - 2) :
    T - K_skip ≥ 2 ∧ (T - K_skip) + K_skip = T := by
  constructor <;> omega

/-- Theorem 8: End-to-end cached latency speedup threshold.
With per-step DiT transformer compute latency `C_dit`, lightweight timestep-embedding
estimator overhead `C_est` paid on all `T` steps, and `K_skip ≤ T` skipped steps,
cached denoising is strictly faster than full `T`-step denoising
(`T * C_est + (T - K_skip) * C_dit < T * C_dit`) iff `T * C_est < K_skip * C_dit`. -/
theorem end_to_end_cache_speedup_threshold
    (T K_skip C_dit C_est : Nat) (hle : K_skip ≤ T) :
    T * C_est + (T - K_skip) * C_dit < T * C_dit ↔
    T * C_est < K_skip * C_dit := by
  have hsplit : (T - K_skip) * C_dit + K_skip * C_dit = T * C_dit := by
    rw [← Nat.add_mul, Nat.sub_add_cancel hle]
  omega

/-- Theorem 9: Monotonicity of non-negative polynomial timestep-embedding delta rescaler.
For any non-negative polynomial coefficients `a2, a1, a0`, larger embedding deltas
`x1 ≤ x2` produce monotonically non-decreasing predicted DiT residual errors
`evalPoly2 a2 a1 a0 x1 ≤ evalPoly2 a2 a1 a0 x2`. -/
theorem poly_estimator_monotone
    (a2 a1 a0 x1 x2 : Nat) (hle : x1 ≤ x2) :
    evalPoly2 a2 a1 a0 x1 ≤ evalPoly2 a2 a1 a0 x2 := by
  unfold evalPoly2
  have hsq : x1 * x1 ≤ x2 * x2 := Nat.mul_le_mul hle hle
  have h2 : a2 * (x1 * x1) ≤ a2 * (x2 * x2) := Nat.mul_le_mul_left a2 hsq
  have h1 : a1 * x1 ≤ a1 * x2 := Nat.mul_le_mul_left a1 hle
  omega

end DiffusionDiTTeaCacheReuse
