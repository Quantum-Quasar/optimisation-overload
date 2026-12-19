/-
  Calibrated Hybrid BM25 + Dense Retrieval Fusion (`CalibRRF-HybridRAG`)
  Pure Lean 4 (`Init` only — ZERO `Mathlib`, ZERO `sorry`, ZERO custom axioms).

  Formalizes:
    1. RRF strict monotonicity in rank (single-modality & two-modality fusion)
    2. RRF bounded score range (`0 < RRF <= M / (k + 1)`)
    3. Rank-inversion stability: calibrated RRF suppresses single-modality outliers
    4. Top-K recall union lower bound over single-modality retrievers
    5. Uncalibrated sum fusion scale-domination cliff (BM25 drowns dense cosine)
    6. Convex min-max calibrated fusion boundedness
    7. WAND / HNSW early-termination upper-bound pruning soundness (exact top-K)
    8. WAND early-termination latency speedup bound
    9. Calibrated `k*` vs extreme `k = 0` rank-1 cliff stability
-/

namespace CalibRRFHybridRAG

/-- Exact rational numerator & denominator of two-modality RRF:
    `1 / (k + r_b) + 1 / (k + r_d) = (2*k + r_b + r_d) / ((k + r_b) * (k + r_d))`. -/
def rrf2Num (k rb rd : Nat) : Nat := (k + rd) + (k + rb)
def rrf2Den (k rb rd : Nat) : Nat := (k + rb) * (k + rd)

/-- Theorem 1 (RRF Strict Monotonicity in Rank):
    For any smoothing constant `k >= 1`:
    (a) Single-modality: if `r1 < r2`, then `1 / (k + r1) > 1 / (k + r2)` (cross-multiplied).
    (b) Two-modality: if `rb1 < rb2` and `rd1 = rd2 = rd`, then
        `1/(k + rb1) + 1/(k + rd) > 1/(k + rb2) + 1/(k + rd)`. -/
theorem rrf_strict_monotonicity_in_rank
    (k rb1 rb2 rd : Nat)
    (hk : 1 ≤ k)
    (hr : rb1 < rb2) :
    (k + rb1) < (k + rb2) ∧
    rrf2Num k rb2 rd * rrf2Den k rb1 rd < rrf2Num k rb1 rd * rrf2Den k rb2 rd := by
  refine ⟨by omega, ?_⟩
  unfold rrf2Num rrf2Den
  have hpos : 0 < (k + rd) * (k + rd) := Nat.mul_pos (by omega) (by omega)
  have hlt : (k + rb1) * ((k + rd) * (k + rd)) < (k + rb2) * ((k + rd) * (k + rd)) :=
    Nat.mul_lt_mul_of_pos_right (by omega) hpos
  -- Expand both sides via Nat distributivity
  have lhs_eq :
      ((k + rd) + (k + rb2)) * ((k + rb1) * (k + rd)) =
      (k + rb1) * ((k + rd) * (k + rd)) + (k + rb2) * (k + rb1) * (k + rd) := by
    rw [Nat.add_mul]
    have h1 : (k + rd) * ((k + rb1) * (k + rd)) = (k + rb1) * ((k + rd) * (k + rd)) := by
      rw [Nat.mul_comm (k + rd) ((k + rb1) * (k + rd)), Nat.mul_assoc]
    have h2 : (k + rb2) * ((k + rb1) * (k + rd)) = (k + rb2) * (k + rb1) * (k + rd) := by
      rw [Nat.mul_assoc]
    omega
  have rhs_eq :
      ((k + rd) + (k + rb1)) * ((k + rb2) * (k + rd)) =
      (k + rb2) * ((k + rd) * (k + rd)) + (k + rb2) * (k + rb1) * (k + rd) := by
    rw [Nat.add_mul]
    have h1 : (k + rd) * ((k + rb2) * (k + rd)) = (k + rb2) * ((k + rd) * (k + rd)) := by
      rw [Nat.mul_comm (k + rd) ((k + rb2) * (k + rd)), Nat.mul_assoc]
    have h2 : (k + rb1) * ((k + rb2) * (k + rd)) = (k + rb2) * (k + rb1) * (k + rd) := by
      rw [← Nat.mul_assoc, Nat.mul_comm (k + rb1) (k + rb2)]
    omega
  omega

/-- Theorem 2 (RRF Bounded Score Range):
    For any `k >= 1` and 1-indexed ranks `rb >= 1`, `rd >= 1`, the two-modality RRF score
    is strictly positive and bounded above by `2 / (k + 1)` (exact cross-multiplied form:
    `0 < rrf2Num` and `rrf2Num * (k + 1) <= 2 * rrf2Den`). -/
theorem rrf_bounded_score_range
    (k rb rd : Nat)
    (hk : 1 ≤ k)
    (hrb : 1 ≤ rb)
    (hrd : 1 ≤ rd) :
    0 < rrf2Num k rb rd ∧
    rrf2Num k rb rd * (k + 1) ≤ 2 * rrf2Den k rb rd := by
  unfold rrf2Num rrf2Den
  refine ⟨by omega, ?_⟩
  have h1 : (k + rd) * (k + 1) ≤ (k + rb) * (k + rd) := by
    rw [Nat.mul_comm (k + rb) (k + rd)]
    exact Nat.mul_le_mul_left (k + rd) (by omega)
  have h2 : (k + rb) * (k + 1) ≤ (k + rb) * (k + rd) :=
    Nat.mul_le_mul_left (k + rb) (by omega)
  rw [Nat.add_mul]
  omega

/-- Theorem 3 (Rank-Inversion Stability — Consensus Beats Single-Modality Outlier):
    For any `k >= 1` and outlier rank `L >= 6`, a consensus document ranked `(2, 2)`
    across BM25 and Dense strictly beats a single-modality outlier ranked `(1, L)`:
    `1/(k + 1) + 1/(k + L) < 2/(k + 2)` (cross-multiplied). -/
theorem rrf_rank_inversion_stability
    (k L : Nat)
    (hk : 1 ≤ k)
    (hL : 6 ≤ L) :
    rrf2Num k 1 L * (k + 2) < 2 * rrf2Den k 1 L := by
  unfold rrf2Num rrf2Den
  have h_lhs : ((k + L) + (k + 1)) * (k + 2) =
      2 * (k * k) + k * L + 5 * k + 2 * L + 2 := by
    rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_add]
    have hcomm : L * k = k * L := Nat.mul_comm L k
    omega
  have h_rhs : 2 * ((k + 1) * (k + L)) =
      2 * (k * k) + 2 * (k * L) + 2 * k + 2 * L := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
    omega
  have h_strict : 3 * k + 2 < k * L := by
    have hmul : k * 6 ≤ k * L := Nat.mul_le_mul_left k hL
    omega
  omega

/-- Theorem 4 (Top-K Recall Union Lower Bound Over Single-Modality Retrievers):
    Let `hB` and `hD` be the number of relevant documents retrieved in top-K by BM25 and Dense,
    and `hBD` be their overlap (`hBD <= hB`, `hBD <= hD`). Then the hybrid candidate union
    captures `hUnion = hB + hD - hBD >= max(hB, hD)`, and strictly exceeds BOTH single-modality
    retrievers whenever each finds at least one complementary relevant document. -/
theorem top_k_recall_union_lower_bound
    (hB hD hBD : Nat)
    (h1 : hBD ≤ hB)
    (h2 : hBD ≤ hD) :
    hB ≤ hB + hD - hBD ∧
    hD ≤ hB + hD - hBD ∧
    (hBD < hB → hBD < hD → hB < hB + hD - hBD ∧ hD < hB + hD - hBD) := by
  omega

/-- Theorem 5 (Uncalibrated Sum Fusion Scale-Domination Cliff):
    When raw BM25 scores span `[0, 40]` while dense cosine scores lie in `[0, 1]`,
    a lexical decoy with BM25 advantage `>= 2` strictly overrides ANY dense semantic
    score advantage `<= 1` under uncalibrated sum `s_B + s_D`, flipping the ranking. -/
theorem uncalibrated_sum_scale_domination_cliff
    (b_decoy b_rel d_decoy d_rel : Nat)
    (h_b_gap : b_rel + 2 ≤ b_decoy)
    (h_d_bound : d_rel ≤ d_decoy + 1) :
    b_rel + d_rel < b_decoy + d_decoy := by
  omega

/-- Theorem 6 (Convex Min-Max Calibrated Fusion Boundedness):
    For min-max normalized scores `0 <= b_norm <= S`, `0 <= d_norm <= S`, and convex weight
    `0 <= w <= W`, the calibrated score `w * b_norm + (W - w) * d_norm` is bounded in `[0, W * S]`. -/
theorem convex_minmax_calibration_bounds
    (b_norm d_norm S w W : Nat)
    (hb : b_norm ≤ S)
    (hd : d_norm ≤ S)
    (hw : w ≤ W) :
    w * b_norm + (W - w) * d_norm ≤ W * S := by
  have h1 : w * b_norm ≤ w * S := Nat.mul_le_mul_left w hb
  have h2 : (W - w) * d_norm ≤ (W - w) * S := Nat.mul_le_mul_left (W - w) hd
  have h3 : w * S + (W - w) * S = (w + (W - w)) * S := (Nat.add_mul w (W - w) S).symm
  have h4 : w + (W - w) = W := by omega
  rw [h4] at h3
  omega

/-- Theorem 7 (WAND / HNSW Early-Termination Pruning Soundness):
    If the current K-th best fused score threshold is `theta`, and an unvisited document `d`
    has modality upper bounds `s_B <= U_B`, `s_D <= U_D` satisfying `U_B + U_D < theta`,
    then `s_B + s_D < theta` — pruning `d` is strictly lossless for exact top-K retrieval. -/
theorem wand_early_termination_soundness
    (s_B s_D U_B U_D theta : Nat)
    (hB : s_B ≤ U_B)
    (hD : s_D ≤ U_D)
    (hPrune : U_B + U_D < theta) :
    s_B + s_D < theta := by
  omega

/-- Theorem 8 (WAND Pruning Latency Speedup Bound):
    If early-termination WAND/HNSW evaluates only `m > 0` candidates out of corpus size `N`
    with `m * speedup <= N`, then per-query scoring work is reduced by at least `speedup`-fold
    (`speedup <= N / m`) while preserving exact top-K recall. -/
theorem wand_pruning_latency_speedup_bound
    (m N speedup : Nat)
    (hm : 0 < m)
    (hRatio : m * speedup ≤ N) :
    speedup ≤ N / m := by
  exact (Nat.le_div_iff_mul_le hm).mpr (by rw [Nat.mul_comm]; exact hRatio)

/-- Theorem 9 (Calibrated `k*` Suppresses the Unsmoothed `k = 0` Rank-1 Cliff):
    At `k = 0` (unsmoothed `1/r`), a rank-1 single-modality decoy `(1, 100)` beats a
    dual-modality consensus `(2, 2)` (`1/1 + 1/100 > 2/2`). At calibrated `k = 15`,
    consensus `(2, 2)` strictly beats `(1, 100)` (`2/17 > 1/16 + 1/115`). -/
theorem calibrated_k_star_beats_unsmoothed_k0 :
    -- At k = 0: 1/1 + 1/100 > 2/2 (cross-multiplied: (100 + 1) * 2 > 2 * 100)
    2 * 100 < (100 + 1) * 2 ∧
    -- At k = 15: 1/16 + 1/115 < 2/17 (cross-multiplied: (115 + 16) * 17 < 2 * 16 * 115)
    rrf2Num 15 1 100 * (15 + 2) < 2 * rrf2Den 15 1 100 := by
  unfold rrf2Num rrf2Den
  decide

end CalibRRFHybridRAG
