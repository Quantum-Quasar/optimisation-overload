/-!
Machine-checked pure Lean 4 (`Init`-only) formal verification for
`video-3d-rope-spatiotemporal-patch` (Wave 29: `TubeMerge-3DRoPE`).

Zero `import Mathlib`, zero `sorry`, zero custom `axiom`s.
Verifies:
  1. Exact 3D-RoPE relative-offset invariance under global shift (`rope3d_relative_offset_invariant`)
  2. Exact 3D-RoPE inner-product phase invariance (`rope3d_phase_diff_invariant`)
  3. Tubelet token compression bound (`tubelet_token_compression_bound`)
  4. Exact quadratic attention FLOP speedup alpha^2 (`quadratic_attention_speedup_exact`)
  5. General quadratic attention speedup inequality (`quadratic_attention_speedup_le`)
  6. Linear KV-cache memory compression (`kv_cache_linear_compression`)
  7. Static-background lossless tubelet merge identity (`static_background_lossless_merge`)
  8. Static-background weighted attention equivalence (`static_background_weighted_attn_exact`)
  9. Uniform subsampling rapid-event miss witness (`uniform_subsampling_event_miss`)
 10. Naive contiguous-index RoPE phase corruption witness (`naive_reindex_corrupts_temporal_offset`)
-/

namespace TubeMerge3DRoPE

/-! ### 1. Exact 3D-RoPE (M-RoPE) Relative-Offset & Phase Invariance -/

/-- 3D spatiotemporal coordinate `(t, h, w)` for M-RoPE / 3D-RoPE. -/
structure Coord3D where
  t : Int
  h : Int
  w : Int
  deriving DecidableEq

/-- Translate a 3D coordinate by `(dt, dh, dw)`. -/
def shift3D (dt dh dw : Int) (p : Coord3D) : Coord3D :=
  ⟨p.t + dt, p.h + dh, p.w + dw⟩

/-- Relative 3D spatiotemporal offset between two tokens `p1` and `p2`. -/
def relOffset3D (p1 p2 : Coord3D) : Coord3D :=
  ⟨p2.t - p1.t, p2.h - p1.h, p2.w - p1.w⟩

/-- Theorem 1: Exact 3D-RoPE relative-offset invariance — shifting both tokens by any
`(dt, dh, dw)` leaves their 3D relative offset identically unchanged. -/
theorem rope3d_relative_offset_invariant (dt dh dw : Int) (p1 p2 : Coord3D) :
    relOffset3D (shift3D dt dh dw p1) (shift3D dt dh dw p2) = relOffset3D p1 p2 := by
  unfold relOffset3D shift3D
  simp only [Coord3D.mk.injEq]
  omega

/-- Linearized 3D-RoPE phase angle at frequency tuple `(ft, fh, fw)`. -/
def ropePhase3D (ft fh fw : Int) (p : Coord3D) : Int :=
  ft * p.t + fh * p.h + fw * p.w

/-- Theorem 2: Exact 3D-RoPE phase-difference invariance — the dot-product phase difference
`phase(p2) - phase(p1)` depends only on `relOffset3D p1 p2` and is invariant to global shifts. -/
theorem rope3d_phase_diff_invariant (ft fh fw dt dh dw : Int) (p1 p2 : Coord3D) :
    ropePhase3D ft fh fw (shift3D dt dh dw p2) - ropePhase3D ft fh fw (shift3D dt dh dw p1) =
      ropePhase3D ft fh fw p2 - ropePhase3D ft fh fw p1 := by
  simp only [ropePhase3D, shift3D]
  have ht : ft * (p2.t + dt) - ft * (p1.t + dt) = ft * p2.t - ft * p1.t := by
    rw [Int.mul_add, Int.mul_add]
    omega
  have hh : fh * (p2.h + dh) - fh * (p1.h + dh) = fh * p2.h - fh * p1.h := by
    rw [Int.mul_add, Int.mul_add]
    omega
  have hw : fw * (p2.w + dw) - fw * (p1.w + dw) = fw * p2.w - fw * p1.w := by
    rw [Int.mul_add, Int.mul_add]
    omega
  omega

/-! ### 2. Tubelet Compression Factor, Quadratic Attention Speedup & KV Footprint -/

/-- Theorem 3: Tubelet token compression bound — merging `S` static tubelet groups of length
`W ≥ 1` (each `W` tokens -> 1 token) while keeping `D` dynamic motion tokens yields
`N_merged = S + D ≤ S * W + D = N_orig`, with strict compression when `S ≥ 1` and `W ≥ 2`. -/
theorem tubelet_token_compression_bound (S D W : Nat) (hS : S ≥ 1) (hW : W ≥ 2) :
    S + D < S * W + D := by
  have hmul : S * 2 ≤ S * W := Nat.mul_le_mul_left S hW
  omega

/-- Theorem 4: Exact quadratic attention FLOP speedup `alpha^2` — if tubelet merging reduces
sequence length by exact factor `alpha` (`N_orig = alpha * N_merged`), then quadratic attention
pairs shrink by exact factor `alpha^2`. -/
theorem quadratic_attention_speedup_exact (alpha N_merged : Nat) :
    (alpha * N_merged) * (alpha * N_merged) = (alpha * alpha) * (N_merged * N_merged) := by
  have h1 : (alpha * N_merged) * (alpha * N_merged) = alpha * (N_merged * (alpha * N_merged)) :=
    Nat.mul_assoc alpha N_merged (alpha * N_merged)
  have h2 : N_merged * (alpha * N_merged) = (N_merged * alpha) * N_merged :=
    (Nat.mul_assoc N_merged alpha N_merged).symm
  have h3 : N_merged * alpha = alpha * N_merged := Nat.mul_comm N_merged alpha
  have h4 : (alpha * N_merged) * N_merged = alpha * (N_merged * N_merged) :=
    Nat.mul_assoc alpha N_merged N_merged
  have h5 : alpha * (alpha * (N_merged * N_merged)) = (alpha * alpha) * (N_merged * N_merged) :=
    (Nat.mul_assoc alpha alpha (N_merged * N_merged)).symm
  rw [h1, h2, h3, h4, h5]

/-- Theorem 5: General quadratic attention speedup inequality — whenever `alpha * N_merged ≤ N_orig`,
`(alpha * alpha) * (N_merged * N_merged) ≤ N_orig * N_orig`. -/
theorem quadratic_attention_speedup_le (alpha N_merged N_orig : Nat)
    (hcomp : alpha * N_merged ≤ N_orig) :
    (alpha * alpha) * (N_merged * N_merged) ≤ N_orig * N_orig := by
  have heq := quadratic_attention_speedup_exact alpha N_merged
  rw [← heq]
  exact Nat.mul_le_mul hcomp hcomp

/-- Theorem 6: Linear KV-cache memory compression — KV-cache footprint scales linearly in
token count, so `alpha`-fold token compression yields exact `alpha`-fold KV-cache reduction. -/
theorem kv_cache_linear_compression (alpha N_merged bytes_per_tok : Nat) :
    (alpha * N_merged) * bytes_per_tok = alpha * (N_merged * bytes_per_tok) := by
  exact Nat.mul_assoc alpha N_merged bytes_per_tok

/-! ### 3. Static-Background Lossless Merging & Weighted Attention Equivalence -/

/-- Sum of `W` identical static patch values `v`. -/
def staticTubeletSum : Nat → Nat → Nat
  | 0, _ => 0
  | W + 1, v => staticTubeletSum W v + v

theorem staticTubeletSum_eq_mul (W v : Nat) :
    staticTubeletSum W v = W * v := by
  induction W with
  | zero => simp [staticTubeletSum]
  | succ k ih =>
    unfold staticTubeletSum
    rw [ih, Nat.succ_mul]

/-- Theorem 7: Static-background lossless merging condition — averaging `W ≥ 1` identical
static patch values `v` recovers `v` with zero reconstruction error. -/
theorem static_background_lossless_merge (W v : Nat) (hW : W ≥ 1) :
    staticTubeletSum W v / W = v := by
  rw [staticTubeletSum_eq_mul]
  have hcomm : W * v = v * W := Nat.mul_comm W v
  rw [hcomm]
  exact Nat.mul_div_cancel v (by omega)

/-- Theorem 8: Static-background weighted attention equivalence — replacing `W` identical
static keys (each contributing score `score` and value `val`) by 1 merged tubelet with
multiplicity weight `W` preserves the exact unnormalized attention numerator and denominator. -/
theorem static_background_weighted_attn_exact (W score val : Nat) :
    staticTubeletSum W (score * val) = (W * score) * val ∧
    staticTubeletSum W score = W * score := by
  constructor
  · rw [staticTubeletSum_eq_mul, Nat.mul_assoc]
  · exact staticTubeletSum_eq_mul W score

/-! ### 4. Failure Witnesses for Uniform Subsampling & Naive Contiguous Re-Indexing -/

/-- Theorem 9: Uniform subsampling event-miss witness — if a rapid motion event occurs at
frame `t_ev` strictly between consecutive uniform samples `k * stride < t_ev < (k + 1) * stride`,
then `t_ev` is not a multiple of `stride` (`t_ev % stride ≠ 0`), so uniform subsampling misses it. -/
theorem uniform_subsampling_event_miss (k stride t_ev : Nat)
    (hlo : k * stride < t_ev)
    (hhi : t_ev < (k + 1) * stride) :
    t_ev % stride ≠ 0 := by
  have hsucc : (k + 1) * stride = k * stride + stride := Nat.succ_mul k stride
  have hgt0 : stride > 0 := by omega
  intro hmod
  have hdiv := Nat.div_add_mod t_ev stride
  have hmul : stride * (t_ev / stride) = t_ev := by omega
  have hcomm : (t_ev / stride) * stride = t_ev := by
    rw [Nat.mul_comm]
    exact hmul
  -- Since k * stride < (t_ev / stride) * stride < (k + 1) * stride, no integer q = t_ev / stride fits
  cases Nat.lt_or_ge k (t_ev / stride) with
  | inr hle =>
    have hm := Nat.mul_le_mul_right stride hle
    omega
  | inl hq_gt =>
    have hge : k + 1 ≤ t_ev / stride := hq_gt
    have hm := Nat.mul_le_mul_right stride hge
    omega

/-- Theorem 10: Naive contiguous-index RoPE corruption witness — if `G ≥ 1` merged static
tubelets of window `W ≥ 2` sit between two events at true times `t1` and `t2 = t1 + G * W`,
naive re-indexing assigns compressed distance `G < G * W`, strictly corrupting temporal phase. -/
theorem naive_reindex_corrupts_temporal_offset (G W : Nat) (hG : G ≥ 1) (hW : W ≥ 2) :
    G < G * W := by
  have hmul : G * 2 ≤ G * W := Nat.mul_le_mul_left G hW
  omega

end TubeMerge3DRoPE
