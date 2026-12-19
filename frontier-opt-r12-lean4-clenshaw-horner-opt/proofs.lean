/-
  Lean 4 Formal Horner's Method Exact Polynomial Equivalence,
  Minimal Multiplication Count (n vs n(n+1)/2), & Estrin's O(log n) Parallel-Depth Tree
  Pure Lean 4 formal proofs (Init only — NO Mathlib, NO sorry, NO custom axiom).

  Covers:
  1. Exact universal algebraic equivalence `hornerEval coeffs x = naivePolyEval coeffs x`
     for ALL `coeffs : List Int` and ALL `x : Int`.
  2. Exact multiplication count theorem: `hornerMults n = n` vs
     `naiveMults n = n * (n + 1) / 2`, proving strict dominance for all `n >= 2`
     and exact `(n + 1) / 2` collapse factor.
  3. Exact universal algebraic equivalence of Estrin's pairwise-split tree
     `estrinEval coeffs x = hornerEval coeffs x = naivePolyEval coeffs x`.
  4. Exact critical-path latency depth collapse of Estrin's `O(log2 n)` tree vs
     Horner's `n`-stage serial FMA dependency chain.
-/

namespace HornerEstrinOpt

/-! ## 1. Exact Universal Algebraic Equivalence: Horner = Naive Monomial Evaluation -/

/-- Exact integer exponentiation `x^k`. -/
def intPow (x : Int) : Nat -> Int
  | 0 => 1
  | k + 1 => x * intPow x k

/-- Naive monomial evaluation accumulating `sum_{i} c_i * x^(k + i)`. -/
def naivePolyAux (coeffs : List Int) (x : Int) (k : Nat) : Int :=
  match coeffs with
  | [] => 0
  | c :: cs => c * intPow x k + naivePolyAux cs x (k + 1)

/-- Standard monomial polynomial evaluation `sum_{k=0}^n c_k * x^k`. -/
def naivePolyEval (coeffs : List Int) (x : Int) : Int :=
  naivePolyAux coeffs x 0

/-- Horner's rule: `c_0 + x * (c_1 + x * (c_2 + ...))`. -/
def hornerEval (coeffs : List Int) (x : Int) : Int :=
  match coeffs with
  | [] => 0
  | c :: cs => c + x * hornerEval cs x

private theorem naivePolyAux_shift (coeffs : List Int) (x : Int) (k : Nat) :
    naivePolyAux coeffs x (k + 1) = x * naivePolyAux coeffs x k := by
  induction coeffs generalizing k with
  | nil =>
    simp only [naivePolyAux, Int.mul_zero]
  | cons c cs ih =>
    simp only [naivePolyAux, intPow]
    rw [ih (k + 1), Int.mul_add]
    have hmul : c * (x * intPow x k) = x * (c * intPow x k) := by ac_rfl
    omega

/-- Theorem 1: Universal algebraic equivalence — Horner's method equals standard
    monomial polynomial evaluation for ALL coefficient lists and ALL `x : Int`. -/
theorem horner_eq_naive (coeffs : List Int) (x : Int) :
    hornerEval coeffs x = naivePolyEval coeffs x := by
  induction coeffs with
  | nil => rfl
  | cons c cs ih =>
    simp only [hornerEval, naivePolyEval, naivePolyAux, intPow, Int.mul_one]
    rw [naivePolyAux_shift cs x 0, ih]
    rfl

/-- Theorem 2: Evaluating any non-empty polynomial at `x = 0` yields its constant term. -/
theorem horner_eval_zero (c : Int) (cs : List Int) :
    hornerEval (c :: cs) 0 = c := by
  simp only [hornerEval, Int.zero_mul, Int.add_zero]

/-- Theorem 3: Exact polynomial splitting identity — evaluating `p ++ q` via Horner
    equals `P(x) + x^(len p) * Q(x)`. -/
theorem horner_eval_append (p q : List Int) (x : Int) :
    hornerEval (p ++ q) x = hornerEval p x + intPow x p.length * hornerEval q x := by
  induction p with
  | nil =>
    simp only [List.nil_append, hornerEval, List.length_nil, intPow, Int.one_mul, Int.zero_add]
  | cons c cs ih =>
    simp only [List.cons_append, hornerEval, List.length_cons, intPow]
    rw [ih, Int.mul_add]
    have hassoc : x * (intPow x cs.length * hornerEval q x) =
        x * intPow x cs.length * hornerEval q x := by ac_rfl
    omega

/-- Theorem 4: Scalar linearity of Horner evaluation: `(k * P)(x) = k * P(x)`. -/
theorem horner_eval_scale (k : Int) (coeffs : List Int) (x : Int) :
    hornerEval (coeffs.map (fun c => k * c)) x = k * hornerEval coeffs x := by
  induction coeffs with
  | nil =>
    simp only [List.map_nil, hornerEval, Int.mul_zero]
  | cons c cs ih =>
    simp only [List.map_cons, hornerEval]
    rw [ih, Int.mul_add]
    have hc : x * (k * hornerEval cs x) = k * (x * hornerEval cs x) := by ac_rfl
    omega

/-! ## 2. Exact Multiplication Count Theorem: `n` vs `n * (n + 1) / 2` -/

/-- Exact multiplication count of naive power-by-power evaluation for degree `n`:
    term `k` computes `c_k * x^k` with `k` multiplications, summing `1 + 2 + ... + n`. -/
def naiveMults : Nat -> Nat
  | 0 => 0
  | n + 1 => naiveMults n + (n + 1)

/-- Exact multiplication count of Horner's rule for a degree `n` polynomial: `n`. -/
def hornerMults (n : Nat) : Nat := n

/-- Theorem 5: Exact doubled triangular-number identity `2 * naiveMults n = n * (n + 1)`. -/
theorem naiveMults_double (n : Nat) :
    2 * naiveMults n = n * (n + 1) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [naiveMults]
    rw [Nat.mul_add, ih, ← Nat.add_mul, Nat.mul_comm]

/-- Theorem 6: Exact closed-form multiplication count `naiveMults n = n * (n + 1) / 2`. -/
theorem naiveMults_eq_closed_form (n : Nat) :
    naiveMults n = n * (n + 1) / 2 := by
  have h := naiveMults_double n
  omega

/-- Theorem 7: Strict dominance of Horner's rule over naive monomial evaluation
    for every polynomial of degree `n >= 2`: `hornerMults n < naiveMults n`. -/
theorem horner_mults_strictly_less_naive (n : Nat) (hn : n >= 2) :
    hornerMults n < naiveMults n := by
  have h := naiveMults_double n
  have hge : 3 * n <= n * (n + 1) := by
    have h1 : 3 <= n + 1 := by omega
    have h2 := Nat.mul_le_mul_left n h1
    have hc : 3 * n = n * 3 := Nat.mul_comm 3 n
    omega
  simp only [hornerMults]
  omega

/-- Theorem 8: Exact `(n + 1) / 2` asymptotic multiplication collapse factor —
    for any `k` with `2 * k <= n + 1`, `k * hornerMults n <= naiveMults n`. -/
theorem horner_mults_collapse_factor (n k : Nat) (hk : 2 * k <= n + 1) :
    k * hornerMults n <= naiveMults n := by
  have h := naiveMults_double n
  have hmul : (2 * k) * n <= (n + 1) * n := Nat.mul_le_mul_right n hk
  have hc1 : (2 * k) * n = 2 * (k * n) := by ac_rfl
  have hc2 : (n + 1) * n = n * (n + 1) := Nat.mul_comm _ _
  simp only [hornerMults]
  omega

/-! ## 3. Exact Universal Equivalence of Estrin's Pairwise-Split Parallel Tree -/

/-- One parallel pairwise FMA contraction level of Estrin's algorithm:
    `[c0, c1, c2, c3, ...] -> [c0 + c1 * x, c2 + c3 * x, ...]`. -/
def estrinPairStep (coeffs : List Int) (x : Int) : List Int :=
  match coeffs with
  | [] => []
  | [c] => [c]
  | c0 :: c1 :: rest => (c0 + c1 * x) :: estrinPairStep rest x

/-- Fuel-bounded Estrin binary-tree evaluation using repeated pairwise contraction
    and squaring `x -> x * x`. -/
def estrinEvalAux : Nat -> List Int -> Int -> Int
  | _, [], _ => 0
  | _, [c], _ => c
  | 0, coeffs, x => hornerEval coeffs x
  | fuel + 1, coeffs, x => estrinEvalAux fuel (estrinPairStep coeffs x) (x * x)

/-- Top-level Estrin polynomial evaluator over arbitrary coefficient lists. -/
def estrinEval (coeffs : List Int) (x : Int) : Int :=
  estrinEvalAux coeffs.length coeffs x

/-- Theorem 9: Each Estrin pairwise contraction halves the coefficient count:
    `(estrinPairStep coeffs x).length = (coeffs.length + 1) / 2`. -/
theorem estrinPairStep_length (coeffs : List Int) (x : Int) :
    (estrinPairStep coeffs x).length = (coeffs.length + 1) / 2 := by
  match coeffs with
  | [] => rfl
  | [_] => simp only [estrinPairStep, List.length_singleton]
  | _ :: _ :: rest =>
    simp only [estrinPairStep, List.length_cons]
    rw [estrinPairStep_length rest x]
    omega

/-- Theorem 10: Single-level Estrin invariance — evaluating the contracted list at `x^2`
    is algebraically identical to evaluating the original list at `x`. -/
theorem estrinPairStep_preserves_eval (coeffs : List Int) (x : Int) :
    hornerEval (estrinPairStep coeffs x) (x * x) = hornerEval coeffs x := by
  match coeffs with
  | [] => rfl
  | [c] =>
    simp only [estrinPairStep, hornerEval, Int.mul_zero, Int.add_zero]
  | c0 :: c1 :: rest =>
    simp only [estrinPairStep, hornerEval]
    rw [estrinPairStep_preserves_eval rest x]
    rw [Int.mul_add]
    have h1 : c1 * x = x * c1 := Int.mul_comm c1 x
    have h2 : x * x * hornerEval rest x = x * (x * hornerEval rest x) := by ac_rfl
    omega

/-- Theorem 11: Fuel-general Estrin invariance — `estrinEvalAux fuel coeffs x = hornerEval coeffs x`
    for ALL `fuel`, `coeffs`, and `x`. -/
theorem estrinEvalAux_eq_horner (fuel : Nat) (coeffs : List Int) (x : Int) :
    estrinEvalAux fuel coeffs x = hornerEval coeffs x := by
  induction fuel generalizing coeffs x with
  | zero =>
    cases coeffs with
    | nil => rfl
    | cons c cs =>
      cases cs with
      | nil => simp only [estrinEvalAux, hornerEval, Int.mul_zero, Int.add_zero]
      | cons c1 rest => rfl
  | succ f ih =>
    cases coeffs with
    | nil => rfl
    | cons c cs =>
      cases cs with
      | nil => simp only [estrinEvalAux, hornerEval, Int.mul_zero, Int.add_zero]
      | cons c1 rest =>
        simp only [estrinEvalAux]
        rw [ih (estrinPairStep (c :: c1 :: rest) x) (x * x)]
        exact estrinPairStep_preserves_eval (c :: c1 :: rest) x

/-- Theorem 12: Exact universal algebraic equivalence of Estrin's tree to Horner's rule. -/
theorem estrin_eq_horner (coeffs : List Int) (x : Int) :
    estrinEval coeffs x = hornerEval coeffs x :=
  estrinEvalAux_eq_horner coeffs.length coeffs x

/-- Theorem 13: Exact universal algebraic equivalence of Estrin's tree to naive monomial evaluation. -/
theorem estrin_eq_naive (coeffs : List Int) (x : Int) :
    estrinEval coeffs x = naivePolyEval coeffs x := by
  rw [estrin_eq_horner, horner_eq_naive]

/-! ## 4. Exact Critical-Path Latency Depth Collapse: Estrin O(log2 n) vs Horner O(n) -/

/-- Horner serial FMA critical-path depth for degree `n`: `n` dependent FMA stages. -/
def hornerDepth (n : Nat) : Nat := n

/-- Estrin parallel FMA tree depth to contract `L` coefficients down to `<= 1`. -/
def estrinDepthAux : Nat -> Nat -> Nat
  | 0, _ => 0
  | _, 0 => 0
  | _, 1 => 0
  | fuel + 1, L => 1 + estrinDepthAux fuel ((L + 1) / 2)

/-- Estrin critical-path FMA depth for a degree `n` polynomial (`n + 1` coefficients). -/
def estrinDepth (n : Nat) : Nat :=
  estrinDepthAux (n + 1) (n + 1)

/-- Theorem 14: Exact `O(log2 n)` upper bound — if `L <= 2^k` and `k <= fuel`,
    Estrin's parallel tree requires at most `k` sequential FMA levels. -/
theorem estrin_depth_log2_upper (k L fuel : Nat) (hL : L <= 2 ^ k) (hf : k <= fuel) :
    estrinDepthAux fuel L <= k := by
  induction k generalizing L fuel with
  | zero =>
    have hL1 : L <= 1 := by simpa using hL
    cases fuel with
    | zero => exact Nat.zero_le 0
    | succ f =>
      cases L with
      | zero => exact Nat.zero_le 0
      | succ l =>
        have hl0 : l = 0 := by omega
        subst hl0
        exact Nat.zero_le 0
  | succ m ih =>
    cases fuel with
    | zero => omega
    | succ f =>
      cases L with
      | zero => exact Nat.zero_le _
      | succ l =>
        cases l with
        | zero => exact Nat.zero_le _
        | succ l' =>
          simp only [estrinDepthAux]
          have hpow : 2 ^ (m + 1) = 2 * 2 ^ m := by
            rw [Nat.pow_succ, Nat.mul_comm]
          have hhalf : (l' + 1 + 1 + 1) / 2 <= 2 ^ m := by omega
          have hrec := ih ((l' + 1 + 1 + 1) / 2) f hhalf (by omega)
          omega

/-- Theorem 15: Exact `k`-level depth for power-of-two coefficient counts `L = 2^k`. -/
theorem estrin_depth_exact_pow2 (k fuel : Nat) (hf : k <= fuel) :
    estrinDepthAux fuel (2 ^ k) = k := by
  induction k generalizing fuel with
  | zero =>
    cases fuel <;> simp only [Nat.pow_zero, estrinDepthAux]
  | succ m ih =>
    cases fuel with
    | zero => omega
    | succ f =>
      have hpow : 2 ^ (m + 1) = 2 * 2 ^ m := by
        rw [Nat.pow_succ, Nat.mul_comm]
      have hge2 : 2 ^ (m + 1) >= 2 := by
        have hp : 2 ^ m >= 1 := Nat.one_le_pow m 2 (by omega)
        omega
      match hval : 2 ^ (m + 1) with
      | 0 => omega
      | 1 => omega
      | n + 2 =>
        simp only [estrinDepthAux]
        have hhalf : (n + 2 + 1) / 2 = 2 ^ m := by omega
        rw [hhalf, ih f (by omega)]
        omega

private theorem pow2_ge_linear_plus_two (k : Nat) (hk : k >= 2) :
    k + 2 <= 2 ^ k := by
  induction k with
  | zero => omega
  | succ m ih =>
    by_cases hm : m < 2
    · have hm1 : m = 1 := by omega
      subst hm1
      decide
    · have hih := ih (by omega)
      have hpow : 2 ^ (m + 1) = 2 * 2 ^ m := by
        rw [Nat.pow_succ, Nat.mul_comm]
      omega

/-- Theorem 16: Strict critical-path depth dominance — for every `k >= 2` and
    degree `n = 2^k - 1` (`n = 3, 7, 15, 31, 63, ...`), Estrin's FMA tree depth
    is strictly smaller than Horner's serial dependency chain. -/
theorem estrin_strictly_shallower_than_horner (k : Nat) (hk : k >= 2) :
    estrinDepth (2 ^ k - 1) < hornerDepth (2 ^ k - 1) := by
  have hge := pow2_ge_linear_plus_two k hk
  have hn1 : 2 ^ k - 1 + 1 = 2 ^ k := by omega
  simp only [estrinDepth, hornerDepth, hn1]
  rw [estrin_depth_exact_pow2 k (2 ^ k) (by omega)]
  omega

/-- Theorem 17: Pipeline FMA latency collapse — for any FMA latency `L_fma >= 1`
    and `k >= 2` (`n = 2^k - 1`), Estrin's critical-path cycle count is strictly
    smaller than Horner's `n * L_fma` serial cycle count. -/
theorem estrin_fma_cycles_lt_horner (k L_fma : Nat) (hk : k >= 2) (hL : L_fma >= 1) :
    estrinDepth (2 ^ k - 1) * L_fma < hornerDepth (2 ^ k - 1) * L_fma := by
  have hdepth := estrin_strictly_shallower_than_horner k hk
  have h1 : estrinDepth (2 ^ k - 1) + 1 <= hornerDepth (2 ^ k - 1) := hdepth
  have hmul := Nat.mul_le_mul_right L_fma h1
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

/-- Theorem 18: Over `3x` critical-path cycle collapse for degree `n = 2^k - 1`
    with `k >= 4` (`n >= 15`, e.g., `n = 15, 31, 63`):
    `3 * (estrinDepth n * L_fma) < hornerDepth n * L_fma`. -/
theorem estrin_over_3x_latency_collapse (k L_fma : Nat) (hk : k >= 4) (hL : L_fma >= 1) :
    3 * (estrinDepth (2 ^ k - 1) * L_fma) < hornerDepth (2 ^ k - 1) * L_fma := by
  have hpow_gt : 3 * k + 1 < 2 ^ k := by
    induction k with
    | zero => omega
    | succ m ih =>
      by_cases hm : m < 4
      · have hm3 : m = 3 := by omega
        subst hm3
        decide
      · have hih := ih (by omega)
        have hpow : 2 ^ (m + 1) = 2 * 2 ^ m := by
          rw [Nat.pow_succ, Nat.mul_comm]
        omega
  have hge : k <= 2 ^ k := by omega
  have hn1 : 2 ^ k - 1 + 1 = 2 ^ k := by omega
  simp only [estrinDepth, hornerDepth, hn1]
  rw [estrin_depth_exact_pow2 k (2 ^ k) hge]
  have h1 : 3 * k + 1 <= 2 ^ k - 1 := by omega
  have hmul := Nat.mul_le_mul_right L_fma h1
  rw [Nat.add_mul, Nat.one_mul] at hmul
  have hassoc : 3 * (k * L_fma) = (3 * k) * L_fma := by ac_rfl
  omega

end HornerEstrinOpt
