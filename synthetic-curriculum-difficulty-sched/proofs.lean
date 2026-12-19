/-!
# Formal Proofs for Online Difficulty-Adaptive RLVR Curriculum Scheduling
(`synthetic-curriculum-difficulty-sched`)

Pure Lean 4 `Init`-core formalization (zero `import Mathlib`, zero `sorry`,
zero custom `axiom`s) proving 9 theorems:

1. `four_mul_add_sq`: Exact identity `4 * (b + d) * b + d * d = (b + d + b) * (b + d + b)`.
2. `bernoulli_var_upper_bound`: Exact discrete Bernoulli variance upper bound `4 * p * (N - p) ≤ N * N` for `p ≤ N`.
3. `bernoulli_var_max_iff`: Unique maximization at the midpoint `p = N / 2`: `4 * p * (N - p) = N * N ↔ 2 * p = N`.
4. `zero_grad_waste_at_zero`: Exact zero-gradient variance identity at `p = 0`.
5. `zero_grad_waste_at_full`: Exact zero-gradient variance identity at `p = N`.
6. `waste_prob_monotone_in_G`: Monotonic decay of the all-same (zero-gradient) group probability in group size `G`: `p^(G+1) + (N-p)^(G+1) ≤ (p^G + (N-p)^G) * N`.
7. `active_prob_monotone_in_G`: Non-zero group-variance probability is monotonically non-decreasing in `G`: `activeNum N p G * N ≤ activeNum N p (G + 1)`.
8. `active_prob_zero_at_boundaries`: At `p = 0` or `p = N`, no finite group size `G ≥ 1` yields non-zero variance (`activeNum = 0`).
9. `effective_compute_speedup_bound`: If curriculum active-rollout rate `aCurr` dominates baseline `aBase` by factor `k` (`k * aBase ≤ aCurr`), then iso-effective-update rollout budgets (`aCurr * rCurr = aBase * rBase`) satisfy `k * rCurr ≤ rBase`.
-/

namespace SyntheticCurriculumDifficultySched

/-- Lemma 1: Exact algebraic square-difference identity for non-negative integers:
    `4 * (b + d) * b + d * d = (b + d + b) * (b + d + b)`. -/
theorem four_mul_add_sq (b d : Nat) :
    4 * (b + d) * b + d * d = (b + d + b) * (b + d + b) := by
  have h1 : 4 * (b + d) * b = 4 * b * b + 4 * d * b := by
    rw [Nat.mul_add, Nat.add_mul]
  have h2 : b + d + b = 2 * b + d := by omega
  rw [h1, h2, Nat.add_mul, Nat.mul_add, Nat.mul_add]
  have m1 : 2 * b * (2 * b) = 4 * b * b := by
    have : 2 * b * (2 * b) = 2 * (2 * (b * b)) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm b 2 b, ← Nat.mul_assoc]
    have : 4 * b * b = 2 * (2 * (b * b)) := by
      rw [Nat.mul_assoc]
      omega
    omega
  have m2 : d * (2 * b) = 2 * (d * b) := by
    rw [Nat.mul_left_comm]
  have m3 : 2 * b * d = 2 * (d * b) := by
    rw [Nat.mul_assoc, Nat.mul_comm b d]
  have m4 : 4 * d * b = 4 * (d * b) := Nat.mul_assoc 4 d b
  omega

/-- Theorem 2: Exact discrete Bernoulli variance upper bound `4 * p * (N - p) ≤ N * N`. -/
theorem bernoulli_var_upper_bound (N p : Nat) (hp : p ≤ N) :
    4 * p * (N - p) ≤ N * N := by
  by_cases hle : N - p ≤ p
  · have hsum : (N - p) + (p - (N - p)) = p := by omega
    have hN : p + (N - p) = N := by omega
    have hid := four_mul_add_sq (N - p) (p - (N - p))
    rw [hsum, hN] at hid
    omega
  · have hsum : p + ((N - p) - p) = N - p := by omega
    have hN : (N - p) + p = N := by omega
    have hid := four_mul_add_sq p ((N - p) - p)
    rw [hsum, hN] at hid
    have hcomm : 4 * (N - p) * p = 4 * p * (N - p) := by
      rw [Nat.mul_assoc, Nat.mul_comm (N - p) p, ← Nat.mul_assoc]
    omega

/-- Theorem 3: Exact discrete Bernoulli variance maximization iff `2 * p = N` (i.e. `p / N = 0.5`). -/
theorem bernoulli_var_max_iff (N p : Nat) (hp : p ≤ N) :
    4 * p * (N - p) = N * N ↔ 2 * p = N := by
  constructor
  · intro heq
    by_cases hle : N - p ≤ p
    · have hsum : (N - p) + (p - (N - p)) = p := by omega
      have hN : p + (N - p) = N := by omega
      have hid := four_mul_add_sq (N - p) (p - (N - p))
      rw [hsum, hN] at hid
      have hsq : (p - (N - p)) * (p - (N - p)) = 0 := by omega
      have hd0 : p - (N - p) = 0 := by
        cases h : p - (N - p) with
        | zero => rfl
        | succ k =>
          rw [h] at hsq
          simp at hsq
      omega
    · have hsum : p + ((N - p) - p) = N - p := by omega
      have hN : (N - p) + p = N := by omega
      have hid := four_mul_add_sq p ((N - p) - p)
      rw [hsum, hN] at hid
      have hcomm : 4 * (N - p) * p = 4 * p * (N - p) := by
        rw [Nat.mul_assoc, Nat.mul_comm (N - p) p, ← Nat.mul_assoc]
      have hsq : ((N - p) - p) * ((N - p) - p) = 0 := by omega
      have hd0 : (N - p) - p = 0 := by
        cases h : (N - p) - p with
        | zero => rfl
        | succ k =>
          rw [h] at hsq
          simp at hsq
      omega
  · intro hmid
    have hq : N - p = p := by omega
    rw [hq, ← hmid]
    have : 4 * p * p = 2 * (2 * (p * p)) := by
      rw [Nat.mul_assoc]
      omega
    have : 2 * p * (2 * p) = 2 * (2 * (p * p)) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm p 2 p, ← Nat.mul_assoc]
    omega

/-- Theorem 4: Exact zero-gradient waste identity at `p = 0` (hardest-first collapse). -/
theorem zero_grad_waste_at_zero (N : Nat) :
    4 * 0 * (N - 0) = 0 := by
  simp

/-- Theorem 5: Exact zero-gradient waste identity at `p = N` (saturated/stale bucket collapse). -/
theorem zero_grad_waste_at_full (N : Nat) :
    4 * N * (N - N) = 0 := by
  simp

/-- Numerator of the all-same (wasted) group probability scaled by `N^G`: `p^G + (N - p)^G`. -/
def wasteNum (N p G : Nat) : Nat :=
  p ^ G + (N - p) ^ G

/-- Numerator of the active (non-zero variance) group probability scaled by `N^G`. -/
def activeNum (N p G : Nat) : Nat :=
  N ^ G - wasteNum N p G

/-- Theorem 6: Monotonic decay of wasted (zero-gradient) group probability in group size `G`:
    `wasteNum N p (G + 1) ≤ wasteNum N p G * N`. -/
theorem waste_prob_monotone_in_G (N p G : Nat) (hp : p ≤ N) :
    wasteNum N p (G + 1) ≤ wasteNum N p G * N := by
  rw [wasteNum, wasteNum, Nat.pow_succ, Nat.pow_succ, Nat.add_mul]
  have h1 : p ^ G * p ≤ p ^ G * N := Nat.mul_le_mul_left _ hp
  have h2 : (N - p) ^ G * (N - p) ≤ (N - p) ^ G * N :=
    Nat.mul_le_mul_left _ (Nat.sub_le N p)
  omega

/-- Helper: `wasteNum N p G ≤ N ^ G` for `G ≥ 1` and `p ≤ N`. -/
theorem wasteNum_le_pow (N p G : Nat) (hp : p ≤ N) (hG : 1 ≤ G) :
    wasteNum N p G ≤ N ^ G := by
  induction G with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero =>
      simp [wasteNum]
      omega
    | succ m =>
      have hk : wasteNum N p (m + 1) ≤ N ^ (m + 1) := ih (by omega)
      have hstep : wasteNum N p (m + 2) ≤ wasteNum N p (m + 1) * N :=
        waste_prob_monotone_in_G N p (m + 1) hp
      have hmul : wasteNum N p (m + 1) * N ≤ N ^ (m + 1) * N :=
        Nat.mul_le_mul_right N hk
      rw [Nat.pow_succ]
      exact Nat.le_trans hstep hmul

/-- Theorem 7: Non-zero group-variance probability is monotonically non-decreasing in `G`:
    `activeNum N p G * N ≤ activeNum N p (G + 1)`. -/
theorem active_prob_monotone_in_G (N p G : Nat) (hp : p ≤ N) (hG : 1 ≤ G) :
    activeNum N p G * N ≤ activeNum N p (G + 1) := by
  have hle1 : wasteNum N p G ≤ N ^ G := wasteNum_le_pow N p G hp hG
  have hle2 : wasteNum N p (G + 1) ≤ wasteNum N p G * N := waste_prob_monotone_in_G N p G hp
  have hle3 : wasteNum N p (G + 1) ≤ N ^ (G + 1) := wasteNum_le_pow N p (G + 1) hp (by omega)
  rw [activeNum, activeNum, Nat.pow_succ, Nat.sub_mul]
  omega

/-- Theorem 8: At `p = 0` or `p = N`, no finite group size `G ≥ 1` can produce non-zero
    advantage variance (`activeNum = 0`). -/
theorem active_prob_zero_at_boundaries (N G : Nat) (hG : 1 ≤ G) :
    activeNum N 0 G = 0 ∧ activeNum N N G = 0 := by
  have h0pow : 0 ^ G = 0 := Nat.zero_pow (by omega)
  constructor
  · simp [activeNum, wasteNum, h0pow]
  · simp [activeNum, wasteNum, h0pow]

/-- Theorem 9: Effective-compute speedup bound.
    If curriculum active-rollout rate `aCurr` is at least `k` times baseline `aBase`
    (`k * aBase ≤ aCurr`, with `0 < aBase`), then for equal effective non-zero-gradient
    rollout work (`aCurr * rCurr = aBase * rBase`), curriculum requires at most `1 / k`
    of baseline rollouts (`k * rCurr ≤ rBase`). -/
theorem effective_compute_speedup_bound (aBase aCurr rBase rCurr k : Nat)
    (hPos : 0 < aBase)
    (hGain : k * aBase ≤ aCurr)
    (hIsoWork : aCurr * rCurr = aBase * rBase) :
    k * rCurr ≤ rBase := by
  have h1 : k * aBase * rCurr ≤ aCurr * rCurr := Nat.mul_le_mul_right rCurr hGain
  rw [hIsoWork] at h1
  have h2 : aBase * (k * rCurr) ≤ aBase * rBase := by
    have hcomm : aBase * (k * rCurr) = k * aBase * rCurr := by
      rw [Nat.mul_left_comm, Nat.mul_assoc]
    rw [hcomm]
    exact h1
  exact Nat.le_of_mul_le_mul_left h2 hPos

end SyntheticCurriculumDifficultySched
