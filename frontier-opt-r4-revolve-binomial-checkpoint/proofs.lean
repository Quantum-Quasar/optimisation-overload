/-
  Formal Verification of Griewank-Walther `Revolve` Optimal Binomial Activation Checkpointing
  Pure Lean 4 (`Init` only — self-contained, complete proofs, no external imports or axioms).

  Models:
  - Pascal's binomial coefficient `choose n k`
  - Revolve capacity function `beta t c = choose (t + c) c`
  - Exact Griewank-Walther optimality recurrence `beta (t + 1) (c + 1) = beta t (c + 1) + beta (t + 1) c`
  - Monotonicity & strict growth in recomputation depth `t` and checkpoint slots `c`
  - Boundary continuity of the closed-form optimal forward recomputation cost
  - Exact closed-form Revolve recomputation cost vs Uniform-Segment and Uniform-Bisect
    checkpointing on concrete `(L, c)` regimes.
-/

namespace RevolveBinomial

/-- Standard Pascal binomial coefficient `C(n, k)`. -/
def choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

/-- Griewank-Walther Revolve range function: `beta(t, c) = C(t + c, c)`,
    the maximum chain length `L` reversible with `c` checkpoint slots and
    at most `t` forward recomputations per step. -/
def beta (t c : Nat) : Nat :=
  choose (t + c) c

/-- Theorem 1: Base case `C(n, 0) = 1`. -/
theorem choose_zero_right (n : Nat) : choose n 0 = 1 := by
  cases n <;> rfl

/-- Theorem 2: Base case `C(0, k + 1) = 0`. -/
theorem choose_zero_left (k : Nat) : choose 0 (k + 1) = 0 := rfl

/-- Theorem 3: Pascal's identity `C(n + 1, k + 1) = C(n, k) + C(n, k + 1)`. -/
theorem choose_succ_succ (n k : Nat) :
    choose (n + 1) (k + 1) = choose n k + choose n (k + 1) := rfl

/-- Helper: `C(n, n) = 1`. -/
theorem choose_diag (n : Nat) : choose n n = 1 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [choose, ih]
    have hgt : ∀ a b, a < b → choose a b = 0 := by
      intro a
      induction a with
      | zero =>
        intro b hb
        cases b with
        | zero => omega
        | succ b' => rfl
      | succ a' iha =>
        intro b hb
        cases b with
        | zero => omega
        | succ b' =>
          simp [choose]
          have h1 : choose a' b' = 0 := iha b' (by omega)
          have h2 : choose a' (b' + 1) = 0 := iha (b' + 1) (by omega)
          omega
    rw [hgt k (k + 1) (by omega)]

/-- Theorem 4: Revolve base case at `t = 0`: `beta(0, c) = 1`. -/
theorem revolve_beta_zero_t (c : Nat) : beta 0 c = 1 := by
  unfold beta
  simp [Nat.zero_add, choose_diag]

/-- Theorem 5: Revolve base case at `c = 0`: `beta(t, 0) = 1`. -/
theorem revolve_beta_zero_c (t : Nat) : beta t 0 = 1 := by
  unfold beta
  exact choose_zero_right (t + 0)

/-- Theorem 6: Exact Griewank-Walther Revolve optimality recurrence:
    `beta(t + 1, c + 1) = beta(t, c + 1) + beta(t + 1, c)`.
    Splitting a chain of length `beta(t + 1, c + 1)` at `m = beta(t, c + 1)`
    leaves `beta(t + 1, c)` for the right subproblem with `c` slots. -/
theorem revolve_beta_recurrence (t c : Nat) :
    beta (t + 1) (c + 1) = beta t (c + 1) + beta (t + 1) c := by
  unfold beta
  have h1 : (t + 1) + (c + 1) = (t + (c + 1)) + 1 := by omega
  have h2 : t + (c + 1) = (t + 1) + c := by omega
  rw [h1, choose_succ_succ, h2, Nat.add_comm]

/-- Theorem 7: Revolve capacity is strictly positive for all `t, c`. -/
theorem revolve_beta_pos (t c : Nat) : 0 < beta t c := by
  induction t generalizing c with
  | zero =>
    rw [revolve_beta_zero_t]
    omega
  | succ t' iht =>
    cases c with
    | zero =>
      rw [revolve_beta_zero_c]
      omega
    | succ c' =>
      rw [revolve_beta_recurrence]
      have h1 := iht (c' + 1)
      omega

/-- Theorem 8: Monotonicity of `beta(t, c)` in recomputation depth `t`. -/
theorem revolve_beta_mono_t (t c : Nat) : beta t c ≤ beta (t + 1) c := by
  cases c with
  | zero =>
    rw [revolve_beta_zero_c, revolve_beta_zero_c]
    exact Nat.le_refl 1
  | succ c' =>
    rw [revolve_beta_recurrence]
    exact Nat.le_add_right _ _

/-- Theorem 9: Monotonicity of `beta(t, c)` in checkpoint slots `c`. -/
theorem revolve_beta_mono_c (t c : Nat) : beta t c ≤ beta t (c + 1) := by
  cases t with
  | zero =>
    rw [revolve_beta_zero_t, revolve_beta_zero_t]
    exact Nat.le_refl 1
  | succ t' =>
    rw [revolve_beta_recurrence]
    exact Nat.le_add_left _ _

/-- Theorem 10: Strict monotonicity in `t` whenever at least 1 checkpoint slot is available. -/
theorem revolve_beta_strict_mono_t (t c : Nat) (hc : 1 ≤ c) :
    beta t c < beta (t + 1) c := by
  cases c with
  | zero => omega
  | succ c' =>
    rw [revolve_beta_recurrence]
    have hpos : 0 < beta (t + 1) c' := revolve_beta_pos (t + 1) c'
    omega

/-- Theorem 11: Exact 1-slot capacity `beta(t, 1) = t + 1`. -/
theorem revolve_beta_linear_c1 (t : Nat) : beta t 1 = t + 1 := by
  induction t with
  | zero =>
    rw [revolve_beta_zero_t]
  | succ t' ih =>
    rw [revolve_beta_recurrence, ih, revolve_beta_zero_c]

/-- Theorem 12: Boundary continuity of the Griewank-Walther closed-form optimal cost
    `R(L, c) = t * L - beta(t - 1, c + 1)` at `L = beta(t + 1, c)`:
    `(t + 1) * L + beta(t + 1, c + 1) = (t + 2) * L + beta(t, c + 1)`. -/
theorem revolve_cost_boundary_continuity (t c : Nat) :
    (t + 1) * beta (t + 1) c + beta (t + 1) (c + 1) =
    (t + 2) * beta (t + 1) c + beta t (c + 1) := by
  rw [revolve_beta_recurrence t c]
  have hmul : (t + 2) * beta (t + 1) c = (t + 1) * beta (t + 1) c + beta (t + 1) c := by
    rw [Nat.succ_mul]
  rw [hmul]
  omega

/-- Closed-form Griewank-Walther optimal recomputation advance count `R(L, c)`
    finding the unique `t` with `beta(t - 1, c) < L ≤ beta(t, c)`. -/
def findRepDepth (L c t fuel : Nat) : Nat :=
  match fuel with
  | 0 => t
  | fuel' + 1 =>
    if L ≤ beta t c then t
    else findRepDepth L c (t + 1) fuel'

def revolveAdvances (L c : Nat) : Nat :=
  if L ≤ 1 then 0
  else
    let t := findRepDepth L c 1 L
    t * L - beta (t - 1) (c + 1)

/-- Structurally recursive Uniform Equal-Bisection checkpointing advance count (`m = L / 2`,
    strict `c`-slot budget). -/
def uniformBisectAux (L c : Nat) : Nat → Nat
  | 0 => 0
  | fuel + 1 =>
    if L ≤ 1 then 0
    else if c ≤ 1 then L * (L - 1) / 2
    else
      let m := L / 2
      m + uniformBisectAux (L - m) (c - 1) fuel + uniformBisectAux m c fuel

def uniformBisectAdvances (L c : Nat) : Nat :=
  uniformBisectAux L c L

/-- Naive Uniform Equal-Segment checkpointing (stores `c` evenly spaced checkpoints,
    reversing each segment of length `s = ceil(L / c)` strictly within 1 slot per segment). -/
def uniformSegmentAdvances (L c : Nat) : Nat :=
  if L ≤ 1 then 0
  else if c ≤ 1 then L * (L - 1) / 2
  else
    let s := (L + c - 1) / c
    let lastStart := (c - 1) * s
    let lastLen := if lastStart < L then L - lastStart else 0
    lastStart + (c - 1) * (s * (s - 1) / 2) + (lastLen * (lastLen - 1) / 2)

/-- Theorem 13: Strict dominance of Revolve over both Uniform-Bisect and Uniform-Segment
    checkpointing across concrete `(L, c)` regimes: `(16, 2)`, `(64, 4)`, `(256, 8)`, and `(1024, 16)`. -/
theorem revolve_dominates_uniform_regimes :
    revolveAdvances 16 2 < uniformBisectAdvances 16 2 ∧
    revolveAdvances 16 2 < uniformSegmentAdvances 16 2 ∧
    revolveAdvances 64 4 < uniformBisectAdvances 64 4 ∧
    revolveAdvances 64 4 < uniformSegmentAdvances 64 4 ∧
    revolveAdvances 256 8 < uniformBisectAdvances 256 8 ∧
    revolveAdvances 256 8 < uniformSegmentAdvances 256 8 ∧
    revolveAdvances 1024 16 < uniformBisectAdvances 1024 16 ∧
    revolveAdvances 1024 16 < uniformSegmentAdvances 1024 16 := by
  decide

end RevolveBinomial
