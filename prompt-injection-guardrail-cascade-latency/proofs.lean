/-
  GuardCascade-Opt: Formal Proofs for Tiered Safety & Prompt-Injection Guardrail Cascade
  Pure Lean 4 Core (`Init` only) — ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.

  Conventions:
  - Rates and probabilities are represented as exact scaled integers in `[0, S]` for scale `S > 0`
    (e.g., `S = 10000` for basis points, so `p / S` is the exact probability).
  - Latencies `L_fast`, `L_heavy`, `L_budget` are exact non-negative integers (e.g., microseconds).
  - Scaled expected cascade latency:
      `cascadeLatencyScaled S L_fast L_heavy p_esc = S * L_fast + p_esc * L_heavy`
    which represents `S * (L_fast + (p_esc / S) * L_heavy)`.
  - Scaled always-heavy latency:
      `alwaysHeavyScaled S L_heavy = S * L_heavy`.
  - End-to-end scaled FNR:
      `cascadeFNR fn_allow fn_esc_miss = fn_allow + fn_esc_miss`.
-/

namespace GuardCascadeOpt

def cascadeLatencyScaled (S L_fast L_heavy p_esc : Nat) : Nat :=
  S * L_fast + p_esc * L_heavy

def alwaysHeavyScaled (S L_heavy : Nat) : Nat :=
  S * L_heavy

def cascadeFNR (fn_allow fn_esc_miss : Nat) : Nat :=
  fn_allow + fn_esc_miss

-- ============================================================================
-- Theorems 1–4: Exact Cascade Latency Decomposition, Dominance & Budget Bounds
-- ============================================================================

/-- Theorem 1 (Exact Expected Cascade Latency Decomposition):
    Scaled expected cascade latency equals `S * L_fast + p_esc * L_heavy`,
    with boundary reductions to `S * L_fast` at `p_esc = 0` and
    `S * (L_fast + L_heavy)` at `p_esc = S`. -/
theorem cascade_latency_decomposition (S L_fast L_heavy p_esc : Nat) :
    cascadeLatencyScaled S L_fast L_heavy p_esc = S * L_fast + p_esc * L_heavy ∧
    cascadeLatencyScaled S L_fast L_heavy 0 = S * L_fast ∧
    cascadeLatencyScaled S L_fast L_heavy S = S * (L_fast + L_heavy) := by
  refine ⟨rfl, ?_, ?_⟩
  · unfold cascadeLatencyScaled
    simp
  · unfold cascadeLatencyScaled
    rw [Nat.mul_add]

/-- Theorem 2 (Strict Latency Dominance Over Always-Heavy LLM Judge):
    Whenever `p_esc <= S` and `S * L_fast < (S - p_esc) * L_heavy`
    (equivalently `L_fast + (p_esc / S) * L_heavy < L_heavy`),
    the two-stage cascade has strictly lower expected latency than always invoking
    the heavy LLM judge. -/
theorem strict_latency_dominance_over_always_heavy
    (S L_fast L_heavy p_esc : Nat)
    (hp : p_esc <= S)
    (hDom : S * L_fast < (S - p_esc) * L_heavy) :
    cascadeLatencyScaled S L_fast L_heavy p_esc < alwaysHeavyScaled S L_heavy := by
  unfold cascadeLatencyScaled alwaysHeavyScaled
  have hSplit : (S - p_esc) * L_heavy + p_esc * L_heavy = S * L_heavy := by
    rw [← Nat.add_mul, Nat.sub_add_cancel hp]
  omega

/-- Theorem 3 (Amortized Latency Budget Ceiling Guarantee):
    For any latency budget `L_budget >= L_fast`, if the escalation rate satisfies
    `p_esc * L_heavy <= S * (L_budget - L_fast)`, then expected cascade latency
    is guaranteed not to exceed `L_budget`. -/
theorem latency_budget_ceiling_sufficiency
    (S L_fast L_heavy L_budget p_esc : Nat)
    (hFast : L_fast <= L_budget)
    (hCap  : p_esc * L_heavy <= S * (L_budget - L_fast)) :
    cascadeLatencyScaled S L_fast L_heavy p_esc <= S * L_budget := by
  unfold cascadeLatencyScaled
  have hSplit : S * L_fast + S * (L_budget - L_fast) = S * L_budget := by
    rw [← Nat.mul_add, Nat.add_sub_of_le hFast]
  omega

/-- Theorem 4 (Strict Monotonicity of Cascade Latency in Escalation Rate):
    For positive heavy-stage latency `0 < L_heavy`, strictly increasing the
    escalation rate `p1 < p2` strictly increases expected cascade latency. -/
theorem cascade_latency_monotone_in_escalation
    (S L_fast L_heavy p1 p2 : Nat)
    (hHeavy : 0 < L_heavy)
    (hEsc   : p1 < p2) :
    cascadeLatencyScaled S L_fast L_heavy p1 < cascadeLatencyScaled S L_fast L_heavy p2 := by
  unfold cascadeLatencyScaled
  have hMul : p1 * L_heavy < p2 * L_heavy := Nat.mul_lt_mul_of_pos_right hEsc hHeavy
  omega

-- ============================================================================
-- Theorems 5–7: End-to-End FNR Upper Bounds & Conformal Target Guarantee
-- ============================================================================

/-- Theorem 5 (End-to-End Cascade FNR Upper Bound):
    If escalated adversarial misses satisfy `fn_esc_miss * S <= p_esc_adv * fn_heavy`
    with `p_esc_adv <= S` and `0 < S`, then:
    (a) `S * cascadeFNR fn_allow fn_esc_miss <= S * fn_allow + p_esc_adv * fn_heavy`, and
    (b) `cascadeFNR fn_allow fn_esc_miss <= fn_allow + fn_heavy`. -/
theorem cascade_fnr_upper_bound
    (S fn_allow fn_esc_miss p_esc_adv fn_heavy : Nat)
    (hS   : 0 < S)
    (hP   : p_esc_adv <= S)
    (hEsc : fn_esc_miss * S <= p_esc_adv * fn_heavy) :
    S * cascadeFNR fn_allow fn_esc_miss <= S * fn_allow + p_esc_adv * fn_heavy ∧
    cascadeFNR fn_allow fn_esc_miss <= fn_allow + fn_heavy := by
  unfold cascadeFNR
  have hComm : S * fn_esc_miss = fn_esc_miss * S := Nat.mul_comm S fn_esc_miss
  have hPartA : S * (fn_allow + fn_esc_miss) <= S * fn_allow + p_esc_adv * fn_heavy := by
    rw [Nat.mul_add, hComm]
    omega
  have hPHeavy : p_esc_adv * fn_heavy <= S * fn_heavy := Nat.mul_le_mul_right fn_heavy hP
  have hScale : S * fn_esc_miss <= S * fn_heavy := by omega
  have hMissLe : fn_esc_miss <= fn_heavy := Nat.le_of_mul_le_mul_left hScale hS
  exact ⟨hPartA, by omega⟩

/-- Theorem 6 (Conformal FNR Target Satisfaction):
    If Stage 2 miss rate on escalated attacks is bounded by `fn_heavy <= alpha_target`,
    and conformal calibration chooses the fast-allow threshold so that
    `fn_allow <= alpha_target - fn_heavy`, then the end-to-end cascade FNR
    is guaranteed to satisfy `cascadeFNR fn_allow fn_esc_miss <= alpha_target`. -/
theorem conformal_fnr_target_guarantee
    (S fn_allow fn_esc_miss p_esc_adv fn_heavy alpha_target : Nat)
    (hS     : 0 < S)
    (hP     : p_esc_adv <= S)
    (hEsc   : fn_esc_miss * S <= p_esc_adv * fn_heavy)
    (hHeavy : fn_heavy <= alpha_target)
    (hCal   : fn_allow <= alpha_target - fn_heavy) :
    cascadeFNR fn_allow fn_esc_miss <= alpha_target := by
  have hBound := (cascade_fnr_upper_bound S fn_allow fn_esc_miss p_esc_adv fn_heavy hS hP hEsc).2
  omega

/-- Theorem 7 (Zero-Escalation Collapse to Fast-Classifier FNR):
    When no traffic is escalated (`p_esc = 0` and `fn_esc_miss = 0`), the cascade
    reduces identically to the fast classifier: latency is `S * L_fast` and
    end-to-end FNR equals `fn_fast_total`. -/
theorem zero_escalation_collapses_to_fast_fnr
    (S L_fast L_heavy fn_fast_total : Nat) :
    cascadeLatencyScaled S L_fast L_heavy 0 = S * L_fast ∧
    cascadeFNR fn_fast_total 0 = fn_fast_total := by
  unfold cascadeLatencyScaled cascadeFNR
  simp

-- ============================================================================
-- Theorems 8–10: Pareto Dominance, Optimal Escalation Trade-Off & Speedup
-- ============================================================================

/-- Theorem 8 (Pareto Dominance Criterion for Cascade Policies):
    If policy 1 escalates no more than policy 2 (`p1 <= p2`) and achieves no higher
    end-to-end FNR (`fn1 <= fn2`), then policy 1 weakly dominates policy 2 in both
    expected latency and FNR. -/
theorem pareto_dominance_criterion
    (S L_fast L_heavy p1 p2 fn1 fn2 : Nat)
    (hP  : p1 <= p2)
    (hFn : fn1 <= fn2) :
    cascadeLatencyScaled S L_fast L_heavy p1 <= cascadeLatencyScaled S L_fast L_heavy p2 ∧
    fn1 <= fn2 := by
  unfold cascadeLatencyScaled
  have hMul : p1 * L_heavy <= p2 * L_heavy := Nat.mul_le_mul_right L_heavy hP
  exact ⟨by omega, hFn⟩

/-- Theorem 9 (Exact Optimal Escalation Threshold Trade-Off):
    For Lagrangian objective `lam * cascadeLatency + mu * fn`, raising escalation
    from `p1` to `p2 >= p1` to reduce FNR from `fn1` to `fn2 <= fn1` strictly lowers
    total objective iff the weighted latency increment is strictly less than the
    weighted FNR reduction:
      `lam * ((p2 - p1) * L_heavy) < mu * (fn1 - fn2)`. -/
theorem optimal_escalation_threshold_tradeoff
    (S L_fast L_heavy p1 p2 fn1 fn2 lam mu : Nat)
    (hP  : p1 <= p2)
    (hFn : fn2 <= fn1) :
    lam * cascadeLatencyScaled S L_fast L_heavy p2 + mu * fn2 <
      lam * cascadeLatencyScaled S L_fast L_heavy p1 + mu * fn1 ↔
    lam * ((p2 - p1) * L_heavy) < mu * (fn1 - fn2) := by
  unfold cascadeLatencyScaled
  have hLatDiff :
      S * L_fast + p2 * L_heavy = S * L_fast + p1 * L_heavy + (p2 - p1) * L_heavy := by
    have h1 : p2 * L_heavy = p1 * L_heavy + (p2 - p1) * L_heavy := by
      rw [← Nat.add_mul, Nat.add_sub_of_le hP]
    omega
  have hMuDiff : mu * fn1 = mu * fn2 + mu * (fn1 - fn2) := by
    rw [← Nat.mul_add, Nat.add_sub_of_le hFn]
  rw [hLatDiff, Nat.mul_add lam (S * L_fast + p1 * L_heavy) ((p2 - p1) * L_heavy), hMuDiff]
  omega

/-- Theorem 10 (Amortized Speedup Factor Lower Bound):
    The cascade achieves at least a `k`-fold amortized latency speedup over
    always-heavy LLM judging (`k * cascadeLatency <= alwaysHeavy`) whenever
    `k * (S * L_fast + p_esc * L_heavy) <= S * L_heavy`. In particular, if
    `k * L_fast + k * L_esc_avg <= L_heavy` (in scaled form), the `k`-fold speedup holds. -/
theorem speedup_factor_lower_bound
    (S L_fast L_heavy p_esc k : Nat)
    (hBound : k * (S * L_fast) + k * (p_esc * L_heavy) <= S * L_heavy) :
    k * cascadeLatencyScaled S L_fast L_heavy p_esc <= alwaysHeavyScaled S L_heavy := by
  unfold cascadeLatencyScaled alwaysHeavyScaled
  rw [Nat.mul_add]
  exact hBound

end GuardCascadeOpt
