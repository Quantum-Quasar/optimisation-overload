/-
  Machine-Checked Lean 4 Core Proofs for `online-conformal-agent-ood` (Wave 16 — Frontier #8).
  Verified with pure Lean 4 core (`/usr/bin/lean` v4.36.0, ZERO `import Mathlib`,
  ZERO `sorry`, ZERO custom `axiom`s).

  Theorems formalized (8 core theorems):
  1. `online_crc_telescoping_sum` & `online_crc_projected_tracking_bound`:
     Exact telescoping identity for unprojected Online CRC and exact upper-bound
     telescoping inequality for lower-clamped Online CRC (`max 0 (lam + gamma*(L - alpha))`)
     over arbitrary non-stationary / adversarial loss sequences.
  2. `bounded_threshold_invariance`:
     Inductive proof that safe-mode absorption (`lam >= lamSafe -> L <= alpha`) keeps
     every iterate strictly inside `[0, lamSafe + gamma * (B - alpha)]` for all t >= 0.
  3. `online_crc_finite_horizon_risk_bound` & `sublinear_sqrt_t_rate_witness`:
     Combines Theorems 1 & 2 into the deterministic finite-horizon tracking bound
     `gamma * sum(L_t - alpha) <= lamSafe + gamma*(B - alpha) - lam0`, plus the
     exact O(1/sqrt(T)) scaling inequality when gamma scales as c / sqrt(T).
  4. `multi_stage_union_bound_risk` & `three_stage_union_bound_preservation`:
     Multi-stage additive union bound over arbitrary stage lists guarantees end-to-end
     risk <= alpha and accuracy >= Acc_oracle - alpha.
  5. `uncoupled_per_stage_aci_violation` & `uncoupled_3stage_5pct_violation`:
     Formalizes Dead End #4: independent per-stage ACI targeting alpha > 0 at each of
     3 stages strictly violates global risk alpha (`1 - (1 - a/S)^3 > a/S`, e.g. 14.26% > 5%).
  6. `kkt_3stage_cauchy_schwarz_optimality` & `kkt_3stage_strictly_beats_equal_split`:
     Exact 3-stage Cauchy-Schwarz identity proving KKT square-root error-budget allocation
     strictly dominates equal-split ACI whenever any two stage cost sensitivities differ.
  7. `slow_gamma_recovery_lower_bound`:
     Formalizes Dead End #2: proves that tiny learning rate gamma requires at least
     `K >= deltaLam / (gamma * (B - alpha))` steps to recover from an abrupt OOD shift.
  8. `excessive_gamma_oscillation_cost_penalty`:
     Formalizes Dead End #3: proves by strict convexity that symmetric threshold oscillation
     `x ± d` (`d != 0`) incurs strictly higher expected cost than steady threshold `x`.
-/

namespace OnlineConformalAgentOOD

/-! ## Helper Arithmetic Lemmas (Pure Lean 4 Core `Int`) -/

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  rcases Int.le_total 0 x with hx | hx
  · exact Int.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hnx hnx
    rw [Int.neg_mul_neg] at hmul
    exact hmul

theorem int_sq_pos_of_ne_zero (x : Int) (hx : x ≠ 0) : 0 < x * x := by
  rcases Int.lt_trichotomy x 0 with hlt | heq | hgt
  · have hnx : 0 < -x := by omega
    have hmul : 0 < (-x) * (-x) := Int.mul_pos hnx hnx
    rw [Int.neg_mul_neg] at hmul
    exact hmul
  · exact absurd heq hx
  · exact Int.mul_pos hgt hgt

/-! ## Theorem 1: Telescoping Online Risk-Control Tracking Error Identity & Bound -/

/-- Cumulative excess loss sum_{t=0}^{T-1} (L_t - alpha) over an arbitrary sequence. -/
def sumExcess (alpha : Int) : List Int → Int
  | [] => 0
  | l :: ls => (l - alpha) + sumExcess alpha ls

/-- Unprojected Online CRC dual iterate: lam_{t+1} = lam_t + gamma * (L_t - alpha). -/
def finalLambda (lam0 gamma alpha : Int) : List Int → Int
  | [] => lam0
  | l :: ls => finalLambda (lam0 + gamma * (l - alpha)) gamma alpha ls

/-- Lower-clamped Online CRC dual iterate: lam_{t+1} = max 0 (lam_t + gamma * (L_t - alpha)). -/
def stepProj (lam gamma alpha l : Int) : Int :=
  if 0 ≤ lam + gamma * (l - alpha) then lam + gamma * (l - alpha) else 0

def finalLambdaProj (lam0 gamma alpha : Int) : List Int → Int
  | [] => lam0
  | l :: ls => finalLambdaProj (stepProj lam0 gamma alpha l) gamma alpha ls

/-- Theorem 1a (Exact Telescoping Identity):
    For ANY non-stationary or adversarial loss sequence,
    lam_T - lam_0 = gamma * sum_{t=0}^{T-1} (L_t - alpha). -/
theorem online_crc_telescoping_sum (gamma alpha : Int) :
    ∀ (losses : List Int) (lam0 : Int),
      finalLambda lam0 gamma alpha losses - lam0 = gamma * sumExcess alpha losses
  | [], lam0 => by
      simp [finalLambda, sumExcess]
  | l :: ls, lam0 => by
      simp only [finalLambda, sumExcess]
      have ih := online_crc_telescoping_sum gamma alpha ls (lam0 + gamma * (l - alpha))
      rw [Int.mul_add]
      omega

/-- Helper: Lower clamping at 0 only increases the iterate relative to the linear step. -/
theorem stepProj_ge_linear (lam gamma alpha l : Int) :
    lam + gamma * (l - alpha) ≤ stepProj lam gamma alpha l := by
  unfold stepProj
  split <;> omega

/-- Theorem 1b (Projected Telescoping Upper Bound):
    With lower clamping `lam_{t+1} = max(0, lam_t + gamma*(L_t - alpha))`,
    the cumulative excess risk is deterministically upper-bounded by the endpoint shift:
    gamma * sum_{t=0}^{T-1} (L_t - alpha) <= lam_T - lam_0. -/
theorem online_crc_projected_tracking_bound (gamma alpha : Int) :
    ∀ (losses : List Int) (lam0 : Int),
      gamma * sumExcess alpha losses ≤ finalLambdaProj lam0 gamma alpha losses - lam0
  | [], lam0 => by
      simp [finalLambdaProj, sumExcess]
  | l :: ls, lam0 => by
      simp only [finalLambdaProj, sumExcess]
      have hstep := stepProj_ge_linear lam0 gamma alpha l
      have ih := online_crc_projected_tracking_bound gamma alpha ls (stepProj lam0 gamma alpha l)
      rw [Int.mul_add]
      omega

/-! ## Theorem 2: Bounded Threshold Invariance Under Safe-Mode Absorption -/

/-- One-step invariance of `[0, lamSafe + gamma * (B - alpha)]` under safe-mode absorption:
    whenever `lam >= lamSafe`, the controller triggers safe fallback so `l <= alpha`. -/
theorem stepProj_invariant
    (lam lamSafe gamma alpha B l : Int)
    (hGamma : 0 ≤ gamma)
    (_hSafeNonneg : 0 ≤ lamSafe)
    (hAlphaB : alpha ≤ B)
    (hLUpper : l ≤ B)
    (hLamLo : 0 ≤ lam)
    (hLamHi : lam ≤ lamSafe + gamma * (B - alpha))
    (hSafeAbsorb : lamSafe ≤ lam → l ≤ alpha) :
    0 ≤ stepProj lam gamma alpha l ∧
      stepProj lam gamma alpha l ≤ lamSafe + gamma * (B - alpha) := by
  have hNonneg : 0 ≤ stepProj lam gamma alpha l := by
    unfold stepProj
    split <;> omega
  have hUpper : stepProj lam gamma alpha l ≤ lamSafe + gamma * (B - alpha) := by
    have hBoundPos : 0 ≤ lamSafe + gamma * (B - alpha) := by
      have h1 : 0 ≤ gamma * (B - alpha) := Int.mul_nonneg hGamma (by omega)
      omega
    unfold stepProj
    split
    · rcases (show lam < lamSafe ∨ lamSafe ≤ lam by omega) with hlt | hge
      · have hdiff : l - alpha ≤ B - alpha := by omega
        have hmul : gamma * (l - alpha) ≤ gamma * (B - alpha) :=
          Int.mul_le_mul_of_nonneg_left hdiff hGamma
        omega
      · have hle : l ≤ alpha := hSafeAbsorb hge
        have hdiff : l - alpha ≤ 0 := by omega
        have hmul : gamma * (l - alpha) ≤ 0 := by
          have := Int.mul_le_mul_of_nonneg_left hdiff hGamma
          simpa using this
        omega
    · exact hBoundPos
  exact ⟨hNonneg, hUpper⟩

/-- Execution of an online controller where safe-mode absorption holds at every step t. -/
def runSafeTrajectory (gamma alpha : Int) (lossFn : Int → Nat → Int) :
    Int → Nat → Int
  | lam0, 0 => lam0
  | lam0, t + 1 =>
      let lamT := runSafeTrajectory gamma alpha lossFn lam0 t
      stepProj lamT gamma alpha (lossFn lamT t)

/-- Theorem 2 (All-Time Bounded Threshold Invariance):
    For ALL horizons t : Nat, the projected Online CRC state remains inside the
    invariant interval `[0, lamSafe + gamma * (B - alpha)]`. -/
theorem bounded_threshold_invariance
    (lam0 lamSafe gamma alpha B : Int)
    (lossFn : Int → Nat → Int)
    (hGamma : 0 ≤ gamma)
    (_hSafeNonneg : 0 ≤ lamSafe)
    (hAlphaB : alpha ≤ B)
    (hInitLo : 0 ≤ lam0)
    (hInitHi : lam0 ≤ lamSafe + gamma * (B - alpha))
    (hLossUpper : ∀ lam t, lossFn lam t ≤ B)
    (hSafeAbsorb : ∀ lam t, lamSafe ≤ lam → lossFn lam t ≤ alpha) :
    ∀ t : Nat,
      0 ≤ runSafeTrajectory gamma alpha lossFn lam0 t ∧
        runSafeTrajectory gamma alpha lossFn lam0 t ≤ lamSafe + gamma * (B - alpha) := by
  intro t
  induction t with
  | zero =>
      simp only [runSafeTrajectory]
      exact ⟨hInitLo, hInitHi⟩
  | succ k ih =>
      simp only [runSafeTrajectory]
      exact stepProj_invariant
        (runSafeTrajectory gamma alpha lossFn lam0 k)
        lamSafe gamma alpha B
        (lossFn (runSafeTrajectory gamma alpha lossFn lam0 k) k)
        hGamma _hSafeNonneg hAlphaB
        (hLossUpper _ k) ih.1 ih.2 (hSafeAbsorb _ k)

/-! ## Theorem 3: Deterministic Finite-Horizon Risk Bound & O(1/sqrt(T)) Rate -/

/-- Theorem 3a (Finite-Horizon Non-Stationary Risk Upper Bound):
    Whenever the final state is bounded by `lamSafe + gamma * (B - alpha)`,
    cumulative excess risk over ANY T-step non-stationary stream satisfies:
    `gamma * sum_{t=0}^{T-1} (L_t - alpha) <= lamSafe + gamma * (B - alpha) - lam0`. -/
theorem online_crc_finite_horizon_risk_bound
    (lam0 lamSafe gamma alpha B : Int)
    (losses : List Int)
    (hEndBound : finalLambdaProj lam0 gamma alpha losses ≤ lamSafe + gamma * (B - alpha)) :
    gamma * sumExcess alpha losses ≤ lamSafe + gamma * (B - alpha) - lam0 := by
  have htel := online_crc_projected_tracking_bound gamma alpha losses lam0
  omega

/-- Theorem 3b (O(1/sqrt(T)) Scaling Witness):
    If `gamma * S <= C` (with `S = sumExcess alpha losses >= 0`) and horizon `T`
    satisfies `C^2 <= gamma^2 * T` (i.e. `gamma >= C / sqrt(T)`), then the squared
    average tracking error satisfies `S^2 <= T` (so `S / T <= 1 / sqrt(T)`). -/
theorem sublinear_sqrt_t_rate_witness
    (gamma S C T : Int)
    (hGammaPos : 0 < gamma)
    (hSNng : 0 ≤ S)
    (hCNng : 0 ≤ C)
    (hTrack : gamma * S ≤ C)
    (hStepScale : C * C ≤ gamma * gamma * T) :
    S * S ≤ T := by
  have hGS_nng : 0 ≤ gamma * S := Int.mul_nonneg (by omega) hSNng
  have hsq1 : (gamma * S) * (gamma * S) ≤ C * C := Int.mul_le_mul hTrack hTrack hGS_nng hCNng
  have hsq2 : (gamma * S) * (gamma * S) ≤ gamma * gamma * T := Int.le_trans hsq1 hStepScale
  have hrearr : (gamma * S) * (gamma * S) = (gamma * gamma) * (S * S) := by
    rw [Int.mul_assoc, ← Int.mul_assoc S gamma S, Int.mul_comm S gamma, Int.mul_assoc, Int.mul_assoc]
  rw [hrearr] at hsq2
  have hgg : 0 < gamma * gamma := Int.mul_pos hGammaPos hGammaPos
  rcases (show T < S * S ∨ S * S ≤ T by omega) with hgt | hle
  · have hstrict : (gamma * gamma) * T < (gamma * gamma) * (S * S) :=
      Int.mul_lt_mul_of_pos_left hgt hgg
    omega
  · exact hle

/-! ## Theorem 4: Multi-Stage Union-Bound Risk Composition -/

def sumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumNat xs

theorem sumNat_monotone :
    ∀ (rs es : List Nat), rs.length = es.length →
      (∀ i, (h1 : i < rs.length) → (h2 : i < es.length) → rs[i] ≤ es[i]) →
      sumNat rs ≤ sumNat es
  | [], [], _, _ => Nat.le_refl 0
  | r :: rs, e :: es, hlen, hpt => by
      simp only [sumNat]
      have h0 : r ≤ e := hpt 0 (by simp) (by simp)
      have hlen' : rs.length = es.length := by
        simp only [List.length_cons] at hlen
        omega
      have htail := sumNat_monotone rs es hlen' (fun i h1 h2 =>
        hpt (i + 1) (by simp; exact h1) (by simp; exact h2))
      exact Nat.add_le_add h0 htail
  | [], _ :: _, hlen, _ => by simp at hlen
  | _ :: _, [], hlen, _ => by simp at hlen

/-- Theorem 4a (Multi-Stage Union-Bound Risk & Accuracy Preservation):
    If each stage risk `r_i <= eps_i` and `sum_i eps_i <= alpha`, then end-to-end
    union-bound risk `sum_i r_i <= alpha` and accuracy `accOracle - sum_i r_i >= accOracle - alpha`. -/
theorem multi_stage_union_bound_risk
    (accOracle alpha : Nat) (stageRisks stageBudgets : List Nat)
    (hlen : stageRisks.length = stageBudgets.length)
    (hpt : ∀ i, (h1 : i < stageRisks.length) → (h2 : i < stageBudgets.length) →
      stageRisks[i] ≤ stageBudgets[i])
    (hBudget : sumNat stageBudgets ≤ alpha) :
    sumNat stageRisks ≤ alpha ∧ accOracle - alpha ≤ accOracle - sumNat stageRisks := by
  have hsum : sumNat stageRisks ≤ sumNat stageBudgets := sumNat_monotone stageRisks stageBudgets hlen hpt
  omega

/-- Theorem 4b (Concrete 3-Stage KKT Budget Check in 1e-4 units, alpha = 500 = 5.00%):
    Retrieval=40 (0.40%), SemCache=122 (1.22%), 3T-Cascade=338 (3.38%) -> sum = 500 <= 500. -/
theorem three_stage_union_bound_preservation :
    sumNat [40, 122, 338] ≤ 500 := by
  decide

/-! ## Theorem 5: Uncoupled Per-Stage ACI Union-Bound Violation (Dead End #4) -/

/-- Theorem 5a (Uncoupled 3-Stage Risk Inflation):
    If 3 independent stages each enforce risk `a / S` with `0 < a < S`, the
    end-to-end failure probability `1 - (1 - a/S)^3` strictly exceeds `a / S`.
    Cleared of denominators (`* S^3`): `S^3 - (S - a)^3 > a * S^2`. -/
theorem uncoupled_per_stage_aci_violation (a S : Int) (ha : 0 < a) (hlt : a < S) :
    a * (S * S) < S * (S * S) - (S - a) * ((S - a) * (S - a)) := by
  have h1 : a * S = S * a := Int.mul_comm a S
  have h2 : a * (S * a) = S * (a * a) := by
    rw [← Int.mul_assoc, Int.mul_comm a S, Int.mul_assoc]
  have h3 : a * (S * S) = S * (S * a) := by
    rw [← Int.mul_assoc, Int.mul_comm a S, Int.mul_assoc, Int.mul_comm a S]
  have hdiff : S * (S * S) - (S - a) * ((S - a) * (S - a)) - a * (S * S) =
      (a * (S - a)) * (S + (S - a)) := by
    simp only [Int.mul_sub, Int.sub_mul, Int.mul_add, Int.mul_assoc]
    rw [h1, h2, h3]
    omega
  have hpos1 : 0 < a * (S - a) := Int.mul_pos ha (by omega)
  have hpos2 : 0 < S + (S - a) := by omega
  have hpos : 0 < (a * (S - a)) * (S + (S - a)) := Int.mul_pos hpos1 hpos2
  omega

/-- Theorem 5b (Concrete 5% Basis-Point Violation):
    At alpha = 5% (500 / 10000), uncoupled 3-stage risk is 14.2625% (> 2.85x alpha). -/
theorem uncoupled_3stage_5pct_violation :
    (10000 : Int) * (10000 * 10000) - 9500 * (9500 * 9500) = 142625000000 ∧
      (142625000000 : Int) > 2 * (500 * 10000 * 10000) := by
  decide

/-! ## Theorem 6: 3-Stage KKT Cost Optimality via Cauchy-Schwarz -/

/-- Exact 3-stage Cauchy-Schwarz algebraic identity in `Int`:
    3*(s1^2 + s2^2 + s3^2) - (s1 + s2 + s3)^2 = (s1 - s2)^2 + (s1 - s3)^2 + (s2 - s3)^2. -/
theorem cauchy_schwarz_3stage_identity (s1 s2 s3 : Int) :
    3 * (s1 * s1 + s2 * s2 + s3 * s3) - (s1 + s2 + s3) * (s1 + s2 + s3) =
      (s1 - s2) * (s1 - s2) + (s1 - s3) * (s1 - s3) + (s2 - s3) * (s2 - s3) := by
  have h12 : s2 * s1 = s1 * s2 := Int.mul_comm s2 s1
  have h13 : s3 * s1 = s1 * s3 := Int.mul_comm s3 s1
  have h23 : s3 * s2 = s2 * s3 := Int.mul_comm s3 s2
  simp only [Int.mul_add, Int.add_mul, Int.sub_mul, Int.mul_sub, h12, h13, h23]
  omega

/-- Theorem 6a (KKT Weak Dominance):
    Equal-split 3-stage cost `3 * (s1^2 + s2^2 + s3^2) / alpha` is always >=
    KKT square-root optimal cost `(s1 + s2 + s3)^2 / alpha`. -/
theorem kkt_3stage_cauchy_schwarz_optimality (s1 s2 s3 : Int) :
    (s1 + s2 + s3) * (s1 + s2 + s3) ≤ 3 * (s1 * s1 + s2 * s2 + s3 * s3) := by
  have hid := cauchy_schwarz_3stage_identity s1 s2 s3
  have h1 := int_sq_nonneg (s1 - s2)
  have h2 := int_sq_nonneg (s1 - s3)
  have h3 := int_sq_nonneg (s2 - s3)
  omega

/-- Theorem 6b (KKT Strict Dominance Whenever Stage Sensitivities Differ):
    Because Retrieval (`s1`) and 3-Tier Cascade (`s3`) have strictly different cost
    sensitivities (`s1 != s3`), KKT re-allocation strictly beats equal-split ACI. -/
theorem kkt_3stage_strictly_beats_equal_split (s1 s2 s3 : Int) (hne : s1 ≠ s3) :
    (s1 + s2 + s3) * (s1 + s2 + s3) < 3 * (s1 * s1 + s2 * s2 + s3 * s3) := by
  have hid := cauchy_schwarz_3stage_identity s1 s2 s3
  have h1 := int_sq_nonneg (s1 - s2)
  have h2 : 0 < (s1 - s3) * (s1 - s3) := int_sq_pos_of_ne_zero (s1 - s3) (by omega)
  have h3 := int_sq_nonneg (s2 - s3)
  omega

/-! ## Theorem 7: Slow-Gamma Recovery Time Lower Bound (Dead End #2) -/

/-- Lemma: If every loss in a length-K list is <= B, then sumExcess alpha losses <= K * (B - alpha). -/
theorem sumExcess_le_len_mul_max (alpha B : Int) :
    ∀ (losses : List Int),
      (∀ l, l ∈ losses → l ≤ B) →
      sumExcess alpha losses ≤ Int.ofNat losses.length * (B - alpha)
  | [], _ => by simp [sumExcess]
  | l :: ls, hall => by
      simp only [sumExcess, List.length_cons]
      have hl : l ≤ B := hall l (by simp)
      have htail := sumExcess_le_len_mul_max alpha B ls (fun x hx => hall x (by simp [hx]))
      have hnat : Int.ofNat (ls.length + 1) = Int.ofNat ls.length + 1 := rfl
      rw [hnat, Int.add_mul, Int.one_mul]
      omega

/-- Theorem 7 (Abrupt-Shift Recovery Lag Under Tiny gamma):
    If an abrupt OOD shift requires threshold increase `deltaLam > 0`, and
    `K * gamma * (B - alpha) < deltaLam`, then after `K` steps the unprojected Online CRC
    threshold strictly fails to reach `lam0 + deltaLam`. -/
theorem slow_gamma_recovery_lower_bound
    (lam0 gamma alpha B deltaLam : Int) (losses : List Int)
    (hGamma : 0 ≤ gamma)
    (hUpper : ∀ l, l ∈ losses → l ≤ B)
    (hTooSlow : Int.ofNat losses.length * gamma * (B - alpha) < deltaLam) :
    finalLambda lam0 gamma alpha losses < lam0 + deltaLam := by
  have htel := online_crc_telescoping_sum gamma alpha losses lam0
  have hsum := sumExcess_le_len_mul_max alpha B losses hUpper
  have hmul : gamma * sumExcess alpha losses ≤ gamma * (Int.ofNat losses.length * (B - alpha)) :=
    Int.mul_le_mul_of_nonneg_left hsum hGamma
  have hcomm : gamma * (Int.ofNat losses.length * (B - alpha)) =
      Int.ofNat losses.length * gamma * (B - alpha) := by
    rw [← Int.mul_assoc, Int.mul_comm gamma (Int.ofNat losses.length)]
  omega

/-! ## Theorem 8: Oscillation Cost-Inflation Inequality Under Excessive gamma (Dead End #3) -/

/-- Convex quadratic fallback cost proxy `c(x) = a*x^2 + b*x + c0` with `a > 0`. -/
def quadCost (a b c0 x : Int) : Int :=
  a * (x * x) + b * x + c0

/-- Theorem 8 (Strict Convexity Cost Penalty of Threshold Oscillation):
    Symmetric threshold oscillation `x ± d` (`d != 0`) around operating point `x`
    incurs strictly higher total cost than holding steady at `x`:
    `c(x + d) + c(x - d) - 2*c(x) = 2 * a * d^2 > 0`. -/
theorem excessive_gamma_oscillation_cost_penalty
    (a b c0 x d : Int) (ha : 0 < a) (hd : d ≠ 0) :
    2 * quadCost a b c0 x < quadCost a b c0 (x + d) + quadCost a b c0 (x - d) := by
  unfold quadCost
  have hxd : d * x = x * d := Int.mul_comm d x
  have hid :
      (a * ((x + d) * (x + d)) + b * (x + d) + c0) +
      (a * ((x - d) * (x - d)) + b * (x - d) + c0) -
      2 * (a * (x * x) + b * x + c0) = 2 * (a * (d * d)) := by
    simp only [Int.mul_add, Int.add_mul, Int.mul_sub, Int.sub_mul, hxd]
    omega
  have hpos : 0 < a * (d * d) := Int.mul_pos ha (int_sq_pos_of_ne_zero d hd)
  omega

end OnlineConformalAgentOOD
