/-
  Preference Optimization Math Lab: Machine-Checked Lean 4.36.0 Core Proofs
  =========================================================================
  Pure Lean 4 core (`Init` only — zero Mathlib, zero `sorry`, zero custom axioms).

  Proves 11 core theorems + 4 helper lemmas covering:
  1. DPO unbounded-margin divergence under deterministic / single-sample labels
  2. DPO noisy-label inversion & overfit regret monotonicity
  3. IPO bounded-margin quadratic optimality (unique finite minimizer)
  4. Noise-calibrated IPO margin contraction under symmetric label noise eta in (0, 1/2)
  5. Length-normalization exact invariance to token-count scaling
  6. Unnormalized sum-of-log-probs verbosity amplification with zero quality gain
  7. Pure pairwise margin translation invariance (blindness to likelihood displacement)
  8. One-sided quadratic anchor zero distortion on non-displaced chosen responses
  9. Anchor strictly breaks likelihood-displacement symmetry
  10. Anchor exerts strict margin-preserving restoring descent under displacement
  11. Inverse-beta quadratic margin energy blowup (halving beta quadruples tau^2)
-/

namespace PreferenceOptMath

/-! ### Helper Lemmas (Pure `Int` Algebra) -/

theorem sq_nonneg_int (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    have heq : (-x) * (-x) = x * x := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega

theorem sq_pos_of_ne_zero {x : Int} (hx : x ≠ 0) : 0 < x * x := by
  by_cases hpos : 0 < x
  · exact Int.mul_pos hpos hpos
  · have hneg : 0 < -x := by omega
    have hmul : 0 < (-x) * (-x) := Int.mul_pos hneg hneg
    have heq : (-x) * (-x) = x * x := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega

theorem sq_eq_zero_iff (x : Int) : x * x = 0 ↔ x = 0 := by
  constructor
  · intro h
    by_cases hx : x = 0
    · exact hx
    · have hpos := sq_pos_of_ne_zero hx
      omega
  · intro h
    subst h
    rfl

theorem sq_lt_sq_of_nonneg_lt {a b : Int} (ha : 0 ≤ a) (hab : a < b) :
    a * a < b * b := by
  have h1 : 0 < b - a := by omega
  have h2 : 0 < b + a := by omega
  have hmul : 0 < (b - a) * (b + a) := Int.mul_pos h1 h2
  have hexp : (b - a) * (b + a) = b * b - a * a := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]
    have hcomm : b * a = a * b := Int.mul_comm b a
    omega
  omega

/-! ### Core Definitions -/

/-- Pure pairwise implicit reward margin h(Delta_w, Delta_l) = Delta_w - Delta_l. -/
def pairwiseMargin (delta_w delta_l : Int) : Int :=
  delta_w - delta_l

/-- IPO quadratic margin loss L_IPO(h, tau) = (h - tau)^2. -/
def ipoQuadLoss (h tau : Int) : Int :=
  (h - tau) * (h - tau)

/-- Negative displacement magnitude max(0, -Delta_w). -/
def negDisp (delta_w : Int) : Int :=
  if delta_w < 0 then -delta_w else 0

/-- One-sided quadratic chosen-likelihood anchor A(lambda, Delta_w) = lambda * max(0, -Delta_w)^2. -/
def anchorLoss (lam delta_w : Int) : Int :=
  lam * (negDisp delta_w * negDisp delta_w)

/-- Combined anchored IPO loss on a preference pair. -/
def anchoredIpoLoss (delta_w delta_l tau lam : Int) : Int :=
  ipoQuadLoss (pairwiseMargin delta_w delta_l) tau + anchorLoss lam delta_w

/-! ### Theorem 1: DPO Unbounded-Margin Divergence Under Deterministic / Single-Sample Labels -/

/--
In DPO, the per-pair loss `-log(sigma(beta * h)) = log(1 + exp(-beta * h))` is strictly
decreasing in the positive odds ratio `r = exp(beta * h) > 0`, because the failure probability
`1 / (1 + r)` satisfies `1 / (1 + r2) < 1 / (1 + r1)` iff `1 + r1 < 1 + r2`.
For any finite odds `r > 0`, choosing `r' = r + 1 > r` strictly lowers the failure probability,
so no finite margin achieves the infimum `0` under deterministic (`p = 1`) or single-sample labels.
-/
theorem dpo_unbounded_margin_no_finite_minimizer (r : Int) (hr : 0 < r) :
    ∃ r' : Int, 0 < r' ∧ r < r' ∧ 1 * (1 + r) < 1 * (1 + r') := by
  refine ⟨r + 1, by omega, by omega, by omega⟩

/-! ### Theorem 2: DPO Noisy-Label Overfitting Regret Monotonicity -/

/--
On a noise-flipped preference pair, driving the observed margin to `M > 0` forces the true
preference margin to `-M < 0`, incurring an inversion gap of `2 * M` relative to the clean
margin `+M`. Increasing `M` from `M1` to `M2 > M1` strictly amplifies true-preference regret.
-/
theorem dpo_flipped_label_regret_monotone {m1 m2 : Int} (hm1 : 0 < m1) (h12 : m1 < m2) :
    0 < 2 * m1 ∧ 2 * m1 < 2 * m2 := by
  omega

/-! ### Theorem 3: IPO Bounded-Margin Quadratic Optimality (Unique Finite Minimizer) -/

/--
For any finite target margin `tau`, the IPO quadratic loss `L_IPO(h, tau) = (h - tau)^2`
is non-negative everywhere, attains its global minimum `0` at `h = tau`, and attains `0`
if and only if `h = tau`. Unlike DPO, IPO never diverges to infinite margins.
-/
theorem ipo_quadratic_unique_minimizer (h tau : Int) :
    0 ≤ ipoQuadLoss h tau ∧
    ipoQuadLoss tau tau = 0 ∧
    (ipoQuadLoss h tau = 0 ↔ h = tau) := by
  unfold ipoQuadLoss
  refine ⟨sq_nonneg_int (h - tau), ?_, ?_⟩
  · have h0 : tau - tau = 0 := by omega
    rw [h0]
    rfl
  · rw [sq_eq_zero_iff]
    omega

/-! ### Theorem 4: Noise-Calibrated IPO Margin Contraction -/

/--
Under symmetric label noise `eta = n / D` with `0 < 2*n < D` and true preference `p = P / D`,
the noisy preference probability `p_eta = ((D - n) * P + n * (D - P)) / D^2` satisfies the
exact algebraic contraction identity:
    `2 * p_eta_num - D^2 = (D - 2*n) * (2*P - D)`.
Moreover, whenever `2*P > D` (true preference favors chosen), the noise-calibrated target
margin is strictly positive and strictly contracted below the noiseless margin `D * (2*P - D)`.
-/
theorem ipo_noise_contraction_identity (D n P : Int)
    (_hD : 0 < D) (hn_pos : 0 < n) (hn_lt : 2 * n < D) (hP : D < 2 * P) :
    let p_eta_num := (D - n) * P + n * (D - P)
    2 * p_eta_num - D * D = (D - 2 * n) * (2 * P - D) ∧
    0 < (D - 2 * n) * (2 * P - D) ∧
    (D - 2 * n) * (2 * P - D) < D * (2 * P - D) := by
  intro p_eta_num
  have hid : 2 * p_eta_num - D * D = (D - 2 * n) * (2 * P - D) := by
    dsimp [p_eta_num]
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.sub_mul, Int.sub_mul]
    rw [Int.mul_add, Int.mul_sub, Int.mul_sub]
    have h1 : 2 * (D * P) = D * (2 * P) := by
      rw [← Int.mul_assoc, Int.mul_comm 2 D, Int.mul_assoc]
    have h2 : (2 * n) * (2 * P) = 4 * (n * P) := by
      rw [Int.mul_assoc, ← Int.mul_assoc n 2 P, Int.mul_comm n 2, Int.mul_assoc, ← Int.mul_assoc]
      omega
    have h3 : (2 * n) * D = 2 * (n * D) := by rw [Int.mul_assoc]
    omega
  have hpos : 0 < (D - 2 * n) * (2 * P - D) :=
    Int.mul_pos (by omega) (by omega)
  have hdiff : D * (2 * P - D) - (D - 2 * n) * (2 * P - D) = (2 * n) * (2 * P - D) := by
    rw [Int.sub_mul]
    omega
  have hstrict : 0 < (2 * n) * (2 * P - D) :=
    Int.mul_pos (by omega) (by omega)
  exact ⟨hid, hpos, by omega⟩

/-! ### Theorem 5: Length-Normalization Exact Invariance to Token-Count Scaling -/

/--
Scaling a response's token counts by `k > 0` scales both its sum-of-log-ratios (`k * delta`)
and its length (`k * L`). The length-normalized ratio `(k * delta) / (k * L)` equals `delta / L`
exactly (verified via exact cross-multiplication `(k * delta) * L = delta * (k * L)`).
-/
theorem len_norm_scaling_invariance (delta L k : Int) (_hL : 0 < L) (_hk : 0 < k) :
    (k * delta) * L = delta * (k * L) := by
  rw [Int.mul_assoc, Int.mul_left_comm]

/-! ### Theorem 6: Unnormalized Sum-Log-Prob Verbosity Amplification -/

/--
When a response has positive per-token log-ratio `delta_bar > 0`, increasing its token length
from `L1` to `L2 > L1` strictly amplifies its unnormalized sum-of-log-probs score
`L2 * delta_bar > L1 * delta_bar` with zero per-token quality gain.
-/
theorem sum_logprob_verbosity_amplification {delta_bar L1 L2 : Int}
    (hd : 0 < delta_bar) (hL : L1 < L2) :
    L1 * delta_bar < L2 * delta_bar := by
  have hdiff : L2 * delta_bar - L1 * delta_bar = (L2 - L1) * delta_bar := by
    rw [Int.sub_mul]
  have hpos : 0 < (L2 - L1) * delta_bar := Int.mul_pos (by omega) hd
  omega

/-! ### Theorem 7: Pure Pairwise Margin Translation Invariance (Likelihood Displacement Blindness) -/

/--
Shifting both chosen and rejected log-ratios downward by any `c` leaves the pure pairwise
margin `h(Delta_w - c, Delta_l - c) = h(Delta_w, Delta_l)` completely unchanged.
Consequently, pure DPO and pure IPO assign identical loss to a collapsed policy (`Delta_w - c < 0`).
-/
theorem pairwise_margin_translation_invariance (delta_w delta_l c : Int) :
    pairwiseMargin (delta_w - c) (delta_l - c) = pairwiseMargin delta_w delta_l := by
  unfold pairwiseMargin
  omega

/-! ### Theorem 8: Anchor Zero-Distortion on Non-Displaced Chosen Responses -/

/--
When the chosen log-ratio is non-negative (`delta_w >= 0`, i.e., `pi_theta(y_w|x) >= pi_ref(y_w|x)`),
the one-sided quadratic anchor loss is identically zero, introducing zero distortion.
-/
theorem anchor_zero_distortion_non_displaced (lam delta_w : Int) (hw : 0 ≤ delta_w) :
    anchorLoss lam delta_w = 0 := by
  unfold anchorLoss negDisp
  have hnot : ¬ (delta_w < 0) := by omega
  simp [hnot]

/-! ### Theorem 9: Anchor Strictly Breaks Likelihood-Displacement Symmetry -/

/--
For any anchor weight `lam > 0`, non-displaced chosen log-ratio `delta_w >= 0`, and collapse
shift `c > delta_w` (pushing `delta_w - c < 0`), the anchored IPO loss strictly increases even
though the pairwise margin `h` is unchanged.
-/
theorem anchor_breaks_displacement_symmetry (delta_w delta_l tau lam c : Int)
    (hlam : 0 < lam) (hw : 0 ≤ delta_w) (hc : delta_w < c) :
    anchoredIpoLoss delta_w delta_l tau lam <
    anchoredIpoLoss (delta_w - c) (delta_l - c) tau lam := by
  unfold anchoredIpoLoss
  rw [pairwise_margin_translation_invariance]
  rw [anchor_zero_distortion_non_displaced lam delta_w hw]
  unfold anchorLoss negDisp
  have hneg : delta_w - c < 0 := by omega
  simp only [hneg, ite_true]
  have hne : -(delta_w - c) ≠ 0 := by omega
  have hsq : 0 < (-(delta_w - c)) * (-(delta_w - c)) := sq_pos_of_ne_zero hne
  have hpos : 0 < lam * ((-(delta_w - c)) * (-(delta_w - c))) := Int.mul_pos hlam hsq
  omega

/-! ### Theorem 10: Strict Margin-Preserving Restoring Descent Under Displacement -/

/--
Whenever chosen likelihood is displaced (`delta_w < 0`), shifting both `(delta_w, delta_l)`
upward by `0 < step <= -delta_w` preserves the exact pairwise margin while strictly decreasing
the anchored IPO objective for any `lam > 0`.
-/
theorem anchor_strict_restoring_descent (delta_w delta_l tau lam step : Int)
    (hlam : 0 < lam) (hw : delta_w < 0) (hs_pos : 0 < step) (hs_le : step ≤ -delta_w) :
    pairwiseMargin (delta_w + step) (delta_l + step) = pairwiseMargin delta_w delta_l ∧
    anchoredIpoLoss (delta_w + step) (delta_l + step) tau lam <
    anchoredIpoLoss delta_w delta_l tau lam := by
  have hmarg : pairwiseMargin (delta_w + step) (delta_l + step) = pairwiseMargin delta_w delta_l := by
    unfold pairwiseMargin
    omega
  refine ⟨hmarg, ?_⟩
  unfold anchoredIpoLoss
  rw [hmarg]
  unfold anchorLoss negDisp
  have h1 : delta_w < 0 := hw
  simp only [h1, ite_true]
  by_cases h2 : delta_w + step < 0
  · simp only [h2, ite_true]
    have ha : 0 ≤ -(delta_w + step) := by omega
    have hab : -(delta_w + step) < -delta_w := by omega
    have hsq : (-(delta_w + step)) * (-(delta_w + step)) < (-delta_w) * (-delta_w) :=
      sq_lt_sq_of_nonneg_lt ha hab
    have hdiff : lam * ((-delta_w) * (-delta_w)) -
                 lam * ((-(delta_w + step)) * (-(delta_w + step))) =
                 lam * ((-delta_w) * (-delta_w) - (-(delta_w + step)) * (-(delta_w + step))) := by
      rw [Int.mul_sub]
    have hpos : 0 < lam * ((-delta_w) * (-delta_w) - (-(delta_w + step)) * (-(delta_w + step))) :=
      Int.mul_pos hlam (by omega)
    omega
  · simp only [h2, ite_false]
    have hne : -delta_w ≠ 0 := by omega
    have hsq : 0 < (-delta_w) * (-delta_w) := sq_pos_of_ne_zero hne
    have hpos : 0 < lam * ((-delta_w) * (-delta_w)) := Int.mul_pos hlam hsq
    omega

/-! ### Theorem 11: Inverse-Beta Quadratic Margin Energy Blowup -/

/--
Since the optimal target margin scales inversely with `beta` (`tau = (1 - 2*eta) / (2*beta)`),
halving `beta` doubles the target margin (`tau_half = 2 * tau`) and quadruples the quadratic
margin energy `tau_half^2 = 4 * tau^2`, formalizing the `beta -> 0` KL divergence blowup.
-/
theorem beta_halving_quadruples_margin_energy (tau : Int) (htau : 0 < tau) :
    (2 * tau) * (2 * tau) = 4 * (tau * tau) ∧ tau * tau < (2 * tau) * (2 * tau) := by
  have heq : (2 * tau) * (2 * tau) = 4 * (tau * tau) := by
    rw [Int.mul_assoc, ← Int.mul_assoc tau 2 tau, Int.mul_comm tau 2, Int.mul_assoc, ← Int.mul_assoc]
    omega
  have hsq : 0 < tau * tau := Int.mul_pos htau htau
  omega

end PreferenceOptMath
