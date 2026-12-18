/-
  Formal Machine-Checked Proofs for `vlm-token-pruning-lab` (Loop 1 & Loop 2).
  Verified with pure Lean 4 core (no external Mathlib, zero `sorry`, zero custom axioms).

  Theorems formalized:
  1. `pre_llm_vit_offload_64x_exact`:
     Exact 64x host-RAM reduction of Pre-LLM ViT-Embedding Offload vs. 32-layer GQA LLM KV cache.
  2. `rev_delta_paging_compression_general` & concrete INT8/FP16 GOP=16 bounds:
     Exact compression inequalities for Hierarchical Reversible ViT-Delta Paging (`Rev-Delta-Paging`)
     over both raw per-frame ViT offload (>9x INT8, >6x FP16 at <=10% active delta) and full LLM KV (>576x).
  3. `facility_location_diminishing_returns` & `st_submod_vlm_objective_submodular`:
     First-principles proof of exact monotonicity and diminishing returns (submodularity) of the
     weighted spatio-temporal facility-location + modular surprise objective `ST-Submod-VLM`
     for arbitrary finite ground sets and non-negative weights/similarities.
  4. `block_local_vs_exact_n2_memory_wall`:
     Exact >3686x peak similarity-matrix memory reduction of block-local Nyström `ST-Submod-VLM`
     versus exact O(N^2) facility location at N = 36,864 (64 frames x 576 patches).
-/

namespace VLMTokenPruningLab

/-! ## 1. Loop-1 Pre-LLM ViT-Embedding Offload Exact 64x Compression -/

/-- Bytes per token for full L-layer GQA LLM KV cache (K + V). -/
def fullKvBytesPerToken (layers nKvHeads headDim bytesPerElem : Nat) : Nat :=
  2 * layers * nKvHeads * headDim * bytesPerElem

/-- Bytes per token for pre-LLM ViT patch embedding. -/
def vitEmbBytesPerToken (dVit bytesPerElem : Nat) : Nat :=
  dVit * bytesPerElem

/-- Exact 64x host-RAM compression for 7B-class GQA VLM (L=32, H_kv=8, d_h=128, d_vit=1024, BF16). -/
theorem pre_llm_vit_offload_64x_exact :
    fullKvBytesPerToken 32 8 128 2 = 64 * vitEmbBytesPerToken 1024 2 := by
  decide

/-! ## 2. Loop-2 Hierarchical Reversible ViT-Delta Paging (`Rev-Delta-Paging`) -/

/-- Raw per-frame ViT offload bytes for a GOP of `G` frames with `P` patches/frame. -/
def rawVitGopBytes (G P bKey : Nat) : Nat :=
  G * P * bKey

/-- Paged bytes for a GOP of `G` frames: 1 keyframe + (G-1) sparse delta frames with `a` active patches each. -/
def deltaPagedGopBytes (G P a bKey bDelta : Nat) : Nat :=
  P * bKey + (G - 1) * a * bDelta

/-- General monotonic compression bound: if active delta patches `a <= aMax`,
    then paged bytes are bounded above by the worst-case `aMax` budget. -/
theorem rev_delta_paging_monotone_in_active (G P a aMax bKey bDelta : Nat) (h : a ≤ aMax) :
    deltaPagedGopBytes G P a bKey bDelta ≤ deltaPagedGopBytes G P aMax bKey bDelta := by
  unfold deltaPagedGopBytes
  have h1 : (G - 1) * a ≤ (G - 1) * aMax := Nat.mul_le_mul_left (G - 1) h
  have h2 : (G - 1) * a * bDelta ≤ (G - 1) * aMax * bDelta := Nat.mul_le_mul_right bDelta h1
  exact Nat.add_le_add_left h2 (P * bKey)

/-- Concrete INT8-delta bound (G=16, P=576, d_vit=1024 FP16 -> bKey=2048, INT8+scale+idx -> bDelta=1028):
    For any active delta count a <= 58 (~10% of 576 patches), Rev-Delta-Paging achieves >= 9x
    host-RAM compression over raw per-frame ViT offload. -/
theorem rev_delta_paging_int8_ge_9x (a : Nat) (ha : a ≤ 58) :
    9 * deltaPagedGopBytes 16 576 a 2048 1028 ≤ rawVitGopBytes 16 576 2048 := by
  have hmono := rev_delta_paging_monotone_in_active 16 576 a 58 2048 1028 ha
  have hmul : 9 * deltaPagedGopBytes 16 576 a 2048 1028 ≤ 9 * deltaPagedGopBytes 16 576 58 2048 1028 :=
    Nat.mul_le_mul_left 9 hmono
  have hbase : 9 * deltaPagedGopBytes 16 576 58 2048 1028 ≤ rawVitGopBytes 16 576 2048 := by
    decide
  exact Nat.le_trans hmul hbase

/-- Concrete FP16 exact-delta bound (G=16, P=576, bKey=2048, bDelta=2050):
    For any active delta count a <= 58 (~10% of 576 patches), Rev-Delta-Paging achieves >= 6x
    host-RAM compression over raw per-frame ViT offload. -/
theorem rev_delta_paging_fp16_ge_6x (a : Nat) (ha : a ≤ 58) :
    6 * deltaPagedGopBytes 16 576 a 2048 2050 ≤ rawVitGopBytes 16 576 2048 := by
  have hmono := rev_delta_paging_monotone_in_active 16 576 a 58 2048 2050 ha
  have hmul : 6 * deltaPagedGopBytes 16 576 a 2048 2050 ≤ 6 * deltaPagedGopBytes 16 576 58 2048 2050 :=
    Nat.mul_le_mul_left 6 hmono
  have hbase : 6 * deltaPagedGopBytes 16 576 58 2048 2050 ≤ rawVitGopBytes 16 576 2048 := by
    decide
  exact Nat.le_trans hmul hbase

/-- Combined compression vs. full 32-layer GQA LLM KV cache:
    64x (ViT offload) * 9x (INT8 Rev-Delta-Paging) = 576x host-RAM reduction. -/
theorem rev_delta_paging_vs_full_kv_ge_576x (a : Nat) (ha : a ≤ 58) :
    576 * deltaPagedGopBytes 16 576 a 2048 1028 ≤ 16 * 576 * fullKvBytesPerToken 32 8 128 2 := by
  have h9 := rev_delta_paging_int8_ge_9x a ha
  have hmul : 64 * (9 * deltaPagedGopBytes 16 576 a 2048 1028) ≤ 64 * rawVitGopBytes 16 576 2048 :=
    Nat.mul_le_mul_left 64 h9
  have heq_lhs : 64 * (9 * deltaPagedGopBytes 16 576 a 2048 1028) =
      576 * deltaPagedGopBytes 16 576 a 2048 1028 := by
    omega
  have heq_rhs : 64 * rawVitGopBytes 16 576 2048 = 16 * 576 * fullKvBytesPerToken 32 8 128 2 := by
    decide
  rw [heq_lhs, heq_rhs] at hmul
  exact hmul

/-! ## 3. Loop-2 `ST-Submod-VLM` Exact Monotonicity & Submodularity (Diminishing Returns) -/

/-- Single ground-token marginal gain of adding candidate similarity `s` to current max coverage `m`. -/
def tokenGain (m s : Nat) : Nat :=
  Nat.max m s - m

/-- Lemma 3a: Facility location coverage is monotone (`m <= max m s`). -/
theorem facility_location_monotone (m s : Nat) : m ≤ Nat.max m s := by
  simp only [Nat.max_def]
  split <;> omega

/-- Lemma 3b: Exact diminishing returns (submodularity) for a single ground token:
    Whenever S <= T (so pointwise coverage m1 <= m2), adding candidate similarity s yields
    a smaller or equal marginal gain on T than on S. -/
theorem facility_location_diminishing_returns (m1 m2 s : Nat) (h : m1 ≤ m2) :
    tokenGain m2 s ≤ tokenGain m1 s := by
  unfold tokenGain
  simp only [Nat.max_def]
  split <;> split <;> omega

/-- Ground-token record for a finite facility-location instance:
    `w` = non-negative importance weight, `mS` = coverage under S, `mT` = coverage under T,
    `s` = similarity to candidate element e. -/
structure GroundToken where
  w  : Nat
  mS : Nat
  mT : Nat
  s  : Nat
  hST : mS ≤ mT

/-- Total weighted facility-location marginal gain of candidate `e` over a finite ground set `V`,
    plus a non-negative modular surprise bonus `phi_e`. -/
def totalMarginalGainS (V : List GroundToken) (phi_e : Nat) : Nat :=
  V.foldr (fun tok acc => tok.w * tokenGain tok.mS tok.s + acc) phi_e

def totalMarginalGainT (V : List GroundToken) (phi_e : Nat) : Nat :=
  V.foldr (fun tok acc => tok.w * tokenGain tok.mT tok.s + acc) phi_e

/-- Theorem 3c: Exact submodularity (diminishing returns) of the full `ST-Submod-VLM` objective
    F(S) = sum_{v in V} w_v * max_{u in S} sim(v, u) + sum_{u in S} phi(u)
    for ANY finite ground set V, arbitrary non-negative weights w_v, and modular surprise bonus phi_e. -/
theorem st_submod_vlm_objective_submodular (V : List GroundToken) (phi_e : Nat) :
    totalMarginalGainT V phi_e ≤ totalMarginalGainS V phi_e := by
  induction V with
  | nil =>
    exact Nat.le_refl phi_e
  | cons tok rest ih =>
    simp only [totalMarginalGainT, totalMarginalGainS, List.foldr_cons]
    have htok : tok.w * tokenGain tok.mT tok.s ≤ tok.w * tokenGain tok.mS tok.s :=
      Nat.mul_le_mul_left tok.w (facility_location_diminishing_returns tok.mS tok.mT tok.s tok.hST)
    exact Nat.add_le_add htok ih

/-! ## 4. Exact O(N^2) Memory Wall vs. Block-Local Nyström Scaling at N = 36,864 -/

/-- At N = 36,864 (64 frames x 576 patches), exact O(N^2) FP32 similarity matrix requires
    strictly more than 3,686x the peak memory of block-local Nyström (M_b = 2,304, m = 160). -/
theorem block_local_vs_exact_n2_memory_wall :
    3686 * (2304 * 160 * 4) < 36864 * 36864 * 4 := by
  decide

end VLMTokenPruningLab
