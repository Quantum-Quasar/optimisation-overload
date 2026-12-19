/-
Machine-checked Lean 4 core proofs for `statistical-watermark-greenlist-detect/` (Wave 34).
Uses pure Lean 4 core (`Init`) only — NO `import Mathlib`, NO `sorry`, NO custom axioms.

Theorems proved (9 formal theorems):
  1. `null_expectation_and_variance_max_bound`:
     Under H0 with green fraction `gamma = g / D` (`0 < g < D`) and length `T > 0`,
     exact scaled mean satisfies `0 < g * T < D * T`, exact scaled variance
     `T * g * (D - g) > 0`, and `4 * g * (D - g) <= D * D` (proving `gamma * (1 - gamma) <= 1/4`).
  2. `hoeffding_exponent_strict_monotonicity`:
     For Hoeffding/Chernoff false-positive exponent `2 * margin^2 * T`, increasing either
     token length `T1 < T2` or detection margin `m1 < m2` strictly increases the exponent
     (exponentially tighter FPR bound).
  3. `z_score_squared_grows_with_length`:
     For fixed positive margin `m > 0`, squared z-score scaling `T * m^2` is strictly increasing
     in token length `T1 < T2`, proving detection power increases monotonically with `T`.
  4. `greenlist_boost_strict_monotonicity_in_delta`:
     For positive green mass `p > 0`, red mass `r > 0`, and bias multipliers `a < b` (`e^delta1 < e^delta2`),
     cross-multiplied boosted probability satisfies `p * a * (p * b + r) < p * b * (p * a + r)`,
     proving `p'_G(delta1) < p'_G(delta2)`.
  5. `greenlist_boost_strictly_above_null`:
     For `p > 0`, `r > 0`, and any positive bias multiplier `1 < a`, boosted green probability
     strictly exceeds unwatermarked probability: `p * (p * a + r) < (p * a) * (p + r)`.
  6. `paraphrase_edit_survival_bound`:
     If watermarked text has `S > mu0` green tokens and `E` token substitutions each corrupt at most
     `c` context windows with `c * E < S - mu0`, surviving green count `S - c * E` stays strictly
     above null expectation `mu0` with margin `(S - mu0) - c * E > 0`.
  7. `paraphrase_attack_break_threshold`:
     Once adversarial edits satisfy `S - mu0 <= c * E`, worst-case surviving green count
     `S - c * E <= mu0` collapses at or below the null expectation (exact `breaks_at` attack cliff).
  8. `entropy_gate_zero_distortion_low_entropy`:
     Setting bias multiplier `a = 1` (`delta = 0`) on low-entropy tokens preserves exact
     probability ratios: `p * 1 * (p + r) = p * (p * 1 + r)` (zero perplexity distortion).
  9. `bigram_vs_unigram_edit_amplification`:
     For `E >= 1` token edits, a 2-token context window (`c = 2`) destroys strictly more watermarked
     positions than a 1-token window (`c = 1`), with exact excess loss `2 * E - E = E > 0`.
-/

namespace StatisticalWatermarkGreenlistDetect

/-- Helper lemma: `4 * g * r <= (g + r) * (g + r)` for all natural numbers `g, r`. -/
private theorem four_mul_le_sq_add (g r : Nat) :
    4 * g * r ≤ (g + r) * (g + r) := by
  have hexp : (g + r) * (g + r) = g * g + 2 * (g * r) + r * r := by
    rw [Nat.mul_add, Nat.add_mul, Nat.add_mul, Nat.mul_comm r g]
    omega
  have ham : 2 * (g * r) ≤ g * g + r * r := by
    rcases Nat.le_total g r with hle | hle
    · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hle
      have he : (g + k) * (g + k) = g * g + 2 * (g * k) + k * k := by
        rw [Nat.mul_add, Nat.add_mul, Nat.add_mul, Nat.mul_comm k g]
        omega
      have hl : 2 * (g * (g + k)) = 2 * (g * g) + 2 * (g * k) := by
        rw [Nat.mul_add]
        omega
      omega
    · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hle
      have he : (r + k) * (r + k) = r * r + 2 * (r * k) + k * k := by
        rw [Nat.mul_add, Nat.add_mul, Nat.add_mul, Nat.mul_comm k r]
        omega
      have hl : 2 * ((r + k) * r) = 2 * (r * r) + 2 * (r * k) := by
        rw [Nat.add_mul, Nat.mul_comm k r]
        omega
      omega
  have h4 : 4 * g * r = 4 * (g * r) := Nat.mul_assoc 4 g r
  omega

/-- Helper lemma: `4 * g * (D - g) <= D * D` for `g <= D`. -/
private theorem four_mul_le_sq_sum (g d : Nat) (h : g ≤ d) :
    4 * g * (d - g) ≤ d * d := by
  have hle := four_mul_le_sq_add g (d - g)
  have hd : g + (d - g) = d := by omega
  rw [hd] at hle
  exact hle

/-- Theorem 1 (Null-Hypothesis Expectation & Variance Ceiling):
    For green fraction `g / D` (`0 < g < D`) and `T > 0`:
    - `0 < g * T < D * T` (strictly interior null mean),
    - `0 < T * g * (D - g)` (strictly positive variance),
    - `4 * g * (D - g) <= D * D` (`gamma * (1 - gamma) <= 1/4`). -/
theorem null_expectation_and_variance_max_bound
    (T g D : Nat)
    (hT : 0 < T)
    (hg : 0 < g)
    (hD : g < D) :
    0 < g * T ∧
    g * T < D * T ∧
    0 < T * g * (D - g) ∧
    4 * g * (D - g) ≤ D * D := by
  have h1 : 0 < g * T := Nat.mul_pos hg hT
  have h2 : g * T < D * T := Nat.mul_lt_mul_of_pos_right hD hT
  have h3 : 0 < T * g * (D - g) := Nat.mul_pos (Nat.mul_pos hT hg) (by omega)
  have h4 : 4 * g * (D - g) ≤ D * D := four_mul_le_sq_sum g D (Nat.le_of_lt hD)
  exact ⟨h1, h2, h3, h4⟩

/-- Theorem 2 (Hoeffding/Chernoff False-Positive Exponent Strict Monotonicity):
    Increasing token length (`T1 < T2`) or green-list margin (`m1 < m2`) strictly increases
    the Hoeffding tail exponent `2 * m * m * T`. -/
theorem hoeffding_exponent_strict_monotonicity
    (T1 T2 m1 m2 : Nat)
    (hT_pos : 0 < T1)
    (hT_lt : T1 < T2)
    (hm_pos : 0 < m1)
    (hm_lt : m1 < m2) :
    2 * m1 * m1 * T1 < 2 * m1 * m1 * T2 ∧
    2 * m1 * m1 * T1 < 2 * m2 * m2 * T1 := by
  have hm1_sq_pos : 0 < 2 * m1 * m1 := Nat.mul_pos (Nat.mul_pos (by omega) hm_pos) hm_pos
  have h_len : 2 * m1 * m1 * T1 < 2 * m1 * m1 * T2 := Nat.mul_lt_mul_of_pos_left hT_lt hm1_sq_pos
  have h_sq : m1 * m1 < m2 * m2 :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_left m1 (Nat.le_of_lt hm_lt))
      (Nat.mul_lt_mul_of_pos_right hm_lt (by omega))
  have h_2sq : 2 * (m1 * m1) < 2 * (m2 * m2) := Nat.mul_lt_mul_of_pos_left h_sq (by omega)
  have ha1 : 2 * m1 * m1 = 2 * (m1 * m1) := Nat.mul_assoc 2 m1 m1
  have ha2 : 2 * m2 * m2 = 2 * (m2 * m2) := Nat.mul_assoc 2 m2 m2
  have h_margin : 2 * m1 * m1 * T1 < 2 * m2 * m2 * T1 := by
    rw [ha1, ha2]
    exact Nat.mul_lt_mul_of_pos_right h_2sq hT_pos
  exact ⟨h_len, h_margin⟩

/-- Theorem 3 (Detection Power / Squared Z-Score Grows Strictly With Sequence Length `T`):
    For fixed positive margin `m > 0` and `T1 < T2`, `T1 * (m * m) < T2 * (m * m)`. -/
theorem z_score_squared_grows_with_length
    (T1 T2 m : Nat)
    (hT : T1 < T2)
    (hm : 0 < m) :
    T1 * (m * m) < T2 * (m * m) :=
  Nat.mul_lt_mul_of_pos_right hT (Nat.mul_pos hm hm)

/-- Theorem 4 (Green-List Probability Boost Strict Monotonicity in Logit Bias `delta`):
    For `p > 0` (green mass), `r > 0` (red mass), and bias multipliers `a < b` (`e^delta1 < e^delta2`),
    cross-multiplied boosted green probability is strictly increasing:
    `p * a * (p * b + r) < p * b * (p * a + r)`. -/
theorem greenlist_boost_strict_monotonicity_in_delta
    (p r a b : Nat)
    (hp : 0 < p)
    (hr : 0 < r)
    (hab : a < b) :
    p * a * (p * b + r) < p * b * (p * a + r) := by
  have hl : p * a * (p * b + r) = (p * a) * (p * b) + (p * r) * a := by
    rw [Nat.mul_add]
    have h1 : p * a * r = p * r * a := by
      rw [Nat.mul_assoc, Nat.mul_comm a r, ← Nat.mul_assoc]
    rw [h1]
  have hr_eq : p * b * (p * a + r) = (p * a) * (p * b) + (p * r) * b := by
    rw [Nat.mul_add]
    have h1 : p * b * (p * a) = p * a * (p * b) := Nat.mul_comm (p * b) (p * a)
    have h2 : p * b * r = p * r * b := by
      rw [Nat.mul_assoc, Nat.mul_comm b r, ← Nat.mul_assoc]
    rw [h1, h2]
  have hpr : 0 < p * r := Nat.mul_pos hp hr
  have hlt : (p * r) * a < (p * r) * b := Nat.mul_lt_mul_of_pos_left hab hpr
  rw [hl, hr_eq]
  exact Nat.add_lt_add_left hlt ((p * a) * (p * b))

/-- Theorem 5 (Green-List Boost Strictly Exceeds Unwatermarked Probability):
    For `p > 0`, `r > 0`, and any bias multiplier `1 < a`, boosted green probability
    strictly beats baseline: `p * (p * a + r) < (p * a) * (p + r)`. -/
theorem greenlist_boost_strictly_above_null
    (p r a : Nat)
    (hp : 0 < p)
    (hr : 0 < r)
    (ha : 1 < a) :
    p * (p * a + r) < (p * a) * (p + r) := by
  have h := greenlist_boost_strict_monotonicity_in_delta p r 1 a hp hr ha
  simpa [Nat.mul_one] using h

/-- Theorem 6 (Paraphrase / Token-Substitution Survival Bound):
    If watermarked text has `S > mu0` green tokens and `E` token substitutions each affect
    at most `c` context windows with `c * E < S - mu0`, then surviving green tokens `S - c * E`
    remain strictly above null expectation `mu0` with exact margin `(S - mu0) - c * E > 0`. -/
theorem paraphrase_edit_survival_bound
    (S mu0 c E : Nat)
    (h_margin : c * E < S - mu0) :
    mu0 < S - c * E ∧
    (S - c * E) - mu0 = (S - mu0) - c * E := by
  omega

/-- Theorem 7 (Paraphrase Attack Break Threshold):
    Once adversarial edits satisfy `S - mu0 <= c * E`, worst-case surviving green count
    `S - c * E <= mu0` collapses at or below the null expectation. -/
theorem paraphrase_attack_break_threshold
    (S mu0 c E : Nat)
    (h_break : S - mu0 ≤ c * E) :
    S - c * E ≤ mu0 := by
  omega

/-- Theorem 8 (Entropy Gate Zero Distortion on Low-Entropy Tokens):
    When the entropy gate disables logit bias (`a = 1`, i.e., `delta = 0`),
    boosted green probability equals the exact unwatermarked probability. -/
theorem entropy_gate_zero_distortion_low_entropy (p r : Nat) :
    p * 1 * (p + r) = p * (p * 1 + r) := by
  simp [Nat.mul_one]

/-- Theorem 9 (Bigram vs Unigram Context-Window Edit Amplification):
    For `E >= 1` token substitutions, a 2-token context hash (`c = 2`) destroys strictly more
    watermarked positions than a 1-token hash (`c = 1`), with exact excess loss `E > 0`. -/
theorem bigram_vs_unigram_edit_amplification
    (E : Nat)
    (hE : 1 ≤ E) :
    E < 2 * E ∧ 2 * E - E = E := by
  omega

end StatisticalWatermarkGreenlistDetect
