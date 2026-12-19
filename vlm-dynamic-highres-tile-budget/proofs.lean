/-
Machine-checked Lean 4 core proofs for `vlm-dynamic-highres-tile-budget/` (Wave 29).
Uses pure Lean 4 core (`Init`) only — ZERO `import Mathlib`, ZERO `sorry`, ZERO custom axioms.

Theorems proved (8 non-trivial core theorems):
  1. `visual_token_budget_ceiling`:
     With `24×24 = 576` full tokens, `12×12 = 144` (`2×2` pooled) tokens, `6×6 = 36` (`4×4` pooled)
     tokens, and a `144`-token thumbnail, the budget invariant
     `576 * kFull + 144 * kP2 + 36 * kP4 + 144 ≤ 1440` guarantees strict compliance;
     specifically `(kFull = 2, kP2 = 0, kP4 = 4)` uses `1,440 ≤ 1,440` tokens — `> 5×` fewer than
     Uniform Max-Tile `13 * 576 = 7,488`.
  2. `spatial_pooling_2x2_token_reduction`:
     Exact `2×2` spatial pooling on a `(2 * h) × (2 * w)` patch grid reduces visual tokens by
     exactly `4×`: `(2 * h) * (2 * w) = 4 * (h * w)` (and `24 * 24 = 4 * (12 * 12) = 576`).
  3. `quadratic_prefill_attention_flop_savings`:
     Under quadratic LLM self-attention `N^2 * D`, reducing visual tokens by factor `p`
     (`nFull = p * nPool`) reduces attention FLOPs by `p^2`:
     `(p * nPool) * (p * nPool) * D = (p * p) * (nPool * nPool * D)` (`p = 4 → 16×` savings).
  4. `aspect_ratio_distortion_bound`:
     For a `1:3` tall document (`W = 672, H = 2016`), a `1×3` tile grid (`336 × 1008`) has exact
     zero aspect-ratio distortion (`672 * 1008 = 2016 * 336`), whereas fixed `1:1` resizing
     (`336 × 336`) distorts the aspect ratio by exactly `3×` (`2016 * 336 = 3 * (672 * 336)`).
  5. `ocr_density_retention_threshold`:
     On a `672 × 2016` document with `20 px` native font height and `d_min = 8 px` legibility cliff:
     Fixed `336×336` resizing shrinks characters to `20 * 336 / 2016 = 3 < 8 px` (illegible),
     whereas `1×3` aspect-preserving tiling (`336 × 1008`) with `1×1` unpooled OCR tiles preserves
     `20 * 1008 / 2016 = 10 ≥ 8 px` (legible).
  6. `entropy_guided_allocation_beats_random_drop`:
     If `nOcr` high-entropy OCR tokens each carry value `vOcr > vBg` (`vBg` for background tokens),
     retaining all `nOcr` OCR tokens yields strictly higher retained utility than any uniform/random
     drop that replaces `k > 0` (`k ≤ nOcr`) OCR tokens with `k` background tokens.
  7. `prefill_latency_monotonicity_and_slo_bound`:
     Under a linear-plus-quadratic prefill latency model `lat(a, b, N) = a * N + b * N * N`,
     `N1 ≤ N2 → lat(a, b, N1) ≤ lat(a, b, N2)`, guaranteeing that enforcing `N ≤ B_max` preserves
     any SLO satisfied at `B_max`.
  8. `uniform_max_tile_quadratic_blowup`:
     Comparing Uniform Max-Tile (`13 * 576 = 7,488` tokens) against `DynTile-VLMBudget` ceiling
     (`1,440` tokens), the quadratic attention term blows up by strictly more than `27×`
     (`27 * (1440 * 1440) < 7488 * 7488`).
-/

namespace VlmDynamicHighresTileBudget

/-- Total visual tokens for `(kFull, kP2, kP4)` tiles plus a `2×2`-pooled thumbnail (`144`). -/
def dynTileTokens (kFull kP2 kP4 : Nat) : Nat :=
  576 * kFull + 144 * kP2 + 36 * kP4 + 144

/-- Theorem 1 (Visual Token Budget Ceiling & `>5×` Reduction vs Uniform Max-Tile):
    Concrete budget check for `(2 full, 0 p2, 4 p4)` = `1,440 ≤ 1,440`, plus monotonicity in
    tile counts and `5 * 1440 < 13 * 576 = 7,488`. -/
theorem visual_token_budget_ceiling
    (kFull kP2 kP4 : Nat)
    (h_full : kFull ≤ 2)
    (h_p2 : kP2 = 0)
    (h_p4 : kP4 ≤ 4) :
    dynTileTokens kFull kP2 kP4 ≤ 1440 ∧
    dynTileTokens 2 0 4 = 1440 ∧
    13 * 576 = 7488 ∧
    5 * 1440 < 13 * 576 := by
  unfold dynTileTokens
  omega

/-- Theorem 2 (Exact `2×2` Spatial Pooling `4×` Token Reduction):
    Pooling a `(2 * h) × (2 * w)` patch grid by `2×2` reduces token count by exactly `4×`. -/
theorem spatial_pooling_2x2_token_reduction (h w : Nat) :
    (2 * h) * (2 * w) = 4 * (h * w) ∧
    (2 * 12) * (2 * 12) = 576 ∧
    12 * 12 = 144 := by
  refine ⟨?_, by decide, by decide⟩
  calc (2 * h) * (2 * w)
      = 2 * (h * (2 * w)) := by rw [Nat.mul_assoc]
    _ = 2 * ((h * 2) * w) := by rw [← Nat.mul_assoc h 2 w]
    _ = 2 * ((2 * h) * w) := by rw [Nat.mul_comm h 2]
    _ = 2 * (2 * (h * w)) := by rw [Nat.mul_assoc 2 h w]
    _ = (2 * 2) * (h * w) := by rw [← Nat.mul_assoc]
    _ = 4 * (h * w) := by rfl

/-- Theorem 3 (Quadratic LLM Prefill Attention FLOP Savings):
    Reducing visual tokens by factor `p` (`nFull = p * nPool`) reduces quadratic attention FLOPs
    `N^2 * D` by exactly `p^2` (`16×` for `2×2` pooling `p = 4`). -/
theorem quadratic_prefill_attention_flop_savings (p nPool D : Nat) :
    (p * nPool) * (p * nPool) * D = (p * p) * (nPool * nPool * D) ∧
    4 * 4 = 16 := by
  refine ⟨?_, by decide⟩
  have h1 : (p * nPool) * (p * nPool) = (p * p) * (nPool * nPool) := by
    calc (p * nPool) * (p * nPool)
        = p * (nPool * (p * nPool)) := by rw [Nat.mul_assoc]
      _ = p * ((nPool * p) * nPool) := by rw [← Nat.mul_assoc nPool p nPool]
      _ = p * ((p * nPool) * nPool) := by rw [Nat.mul_comm nPool p]
      _ = p * (p * (nPool * nPool)) := by rw [Nat.mul_assoc p nPool nPool]
      _ = (p * p) * (nPool * nPool) := by rw [← Nat.mul_assoc]
  rw [h1, Nat.mul_assoc]

/-- Theorem 4 (Aspect-Ratio Preservation vs Fixed `336×336` Distortion Bound):
    For a `672 × 2016` (`1:3`) tall document, a `1×3` grid (`336 × 1008`) preserves exact aspect
    ratio (`672 * 1008 = 2016 * 336`), whereas fixed `336×336` resizing distorts aspect ratio
    by exactly `3×` (`2016 * 336 = 3 * (672 * 336)`). -/
theorem aspect_ratio_distortion_bound :
    672 * 1008 = 2016 * 336 ∧
    2016 * 336 = 3 * (672 * 336) ∧
    672 * 336 < 2016 * 336 := by
  decide

/-- Theorem 5 (OCR Pixel-Density Legibility Retention Threshold):
    For `20 px` native text on a `2016 px`-tall document with `8 px` minimum legibility threshold:
    fixed `336×336` resizing collapses effective character height to `3 < 8 px` (illegible),
    whereas `1×3` tiling (`1008 px`) with unpooled `1×1` OCR tiles retains `10 ≥ 8 px` (legible). -/
theorem ocr_density_retention_threshold :
    (20 * 336) / 2016 = 3 ∧
    (20 * 336) / 2016 < 8 ∧
    (20 * 1008) / 2016 = 10 ∧
    8 ≤ (20 * 1008) / 2016 := by
  decide

/-- Theorem 6 (Entropy-Guided Allocation Strictly Beats Random Token Drop):
    When OCR tokens have value `vOcr > vBg`, keeping all `nOcr` OCR tokens yields strictly
    higher retained information than replacing `k > 0` (`k ≤ nOcr`) OCR tokens with background. -/
theorem entropy_guided_allocation_beats_random_drop
    (nOcr k vOcr vBg : Nat)
    (h_val : vBg < vOcr)
    (h_k_pos : 0 < k)
    (h_k_le : k ≤ nOcr) :
    (nOcr - k) * vOcr + k * vBg < nOcr * vOcr := by
  have h_split : (nOcr - k) * vOcr + k * vOcr = nOcr * vOcr := by
    rw [← Nat.add_mul, Nat.sub_add_cancel h_k_le]
  have h_lt : k * vBg < k * vOcr := Nat.mul_lt_mul_of_pos_left h_val h_k_pos
  omega

/-- Linear-plus-quadratic prefill latency model `a * N + b * N * N`. -/
def prefillLatModel (a b N : Nat) : Nat :=
  a * N + b * (N * N)

/-- Theorem 7 (Prefill Latency Monotonicity & SLO Budget Compliance):
    Prefill latency is monotonically non-decreasing in visual token count `N`, so enforcing
    `N ≤ bMax` guarantees `prefillLatModel a b N ≤ slo` whenever `prefillLatModel a b bMax ≤ slo`. -/
theorem prefill_latency_monotonicity_and_slo_bound
    (a b N bMax slo : Nat)
    (h_budget : N ≤ bMax)
    (h_slo : prefillLatModel a b bMax ≤ slo) :
    prefillLatModel a b N ≤ slo := by
  unfold prefillLatModel at *
  have h_lin : a * N ≤ a * bMax := Nat.mul_le_mul_left a h_budget
  have h_sq : N * N ≤ bMax * bMax := Nat.mul_le_mul h_budget h_budget
  have h_quad : b * (N * N) ≤ b * (bMax * bMax) := Nat.mul_le_mul_left b h_sq
  omega

/-- Theorem 8 (Uniform Max-Tile Quadratic Blowup Bound):
    At `13 * 576 = 7,488` visual tokens (Uniform Max-Tile 12 + thumbnail), the quadratic
    attention term is strictly more than `27×` larger than at the `1,440`-token budget ceiling. -/
theorem uniform_max_tile_quadratic_blowup :
    27 * (1440 * 1440) < 7488 * 7488 := by
  decide

end VlmDynamicHighresTileBudget
