/-
  Formal Verification of Sophia Second-Order Clipped Preconditioner via
  Rademacher Hutchinson Diagonal Hessian Estimation.
  Pure Lean 4 (`Init` only — complete self-contained proofs, no external imports or axioms).

  Models:
  - Exhaustive Rademacher ensemble `{-1, +1}^d` (`allRademacher d`, cardinality `2^d`)
  - Exact diagonal unbiasedness: `sum_{z in {-1,+1}^d} z_i (H z)_i = 2^d * H_{ii}`
    (all off-diagonal terms `i != j` cancel identically to 0)
  - Zero-variance Rademacher recovery on diagonal Hessians
  - Elementwise clipping `clipInt u rho` boundedness `|clip(u, -rho, rho)| <= rho`
  - Curvature floor positivity `max(h, eps) > 0` protecting against negative eigenvalues
  - Asymptotic & amortized HVP complexity collapse `O(k / T)` vs `O(d)`.
-/

namespace SophiaHutchinson

/-- Generate all `2^d` Rademacher sign vectors in `{-1, +1}^d`. -/
def allRademacher : Nat → List (List Int)
  | 0 => [[]]
  | d + 1 =>
    (allRademacher d).map (fun z => (1 : Int) :: z) ++
    (allRademacher d).map (fun z => (-1 : Int) :: z)

/-- Safe 0-padded list indexing. -/
def getOr0 : List Int → Nat → Int
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: xs, n + 1 => getOr0 xs n

/-- Sum of an integer list. -/
def sumList : List Int → Int
  | [] => 0
  | x :: xs => x + sumList xs

/-- Inner product of two integer vectors. -/
def dot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dot as bs

/-- Elementwise clipping to `[-rho, rho]`. -/
def clipInt (u rho : Int) : Int :=
  if u > rho then rho
  else if u < -rho then -rho
  else u

/-- Integer absolute value. -/
def absInt (x : Int) : Int :=
  if x < 0 then -x else x

/-- Curvature floor `max(h, eps)` for non-convex Hessian safety. -/
def curvFloor (h eps : Int) : Int :=
  if h < eps then eps else h

/-- Helper: `sumList` distributes over list append. -/
theorem sumList_append (xs ys : List Int) :
    sumList (xs ++ ys) = sumList xs + sumList ys := by
  induction xs with
  | nil => simp [sumList]
  | cons x rest ih =>
    simp [sumList, ih, Int.add_assoc]

/-- Helper: `sumList` of a constant-mapped list. -/
theorem sumList_map_const {α : Type} (xs : List α) (c : Int) :
    sumList (xs.map (fun _ => c)) = Int.ofNat xs.length * c := by
  induction xs with
  | nil => simp [sumList]
  | cons _ rest ih =>
    simp only [List.map_cons, sumList, List.length_cons, ih]
    have h : Int.ofNat (rest.length + 1) = Int.ofNat rest.length + 1 := rfl
    rw [h, Int.add_mul, Int.one_mul]
    omega

/-- Helper: `sumList` is linear in pointwise addition of mapped functions. -/
theorem sumList_map_add {α : Type} (xs : List α) (f g : α → Int) :
    sumList (xs.map (fun x => f x + g x)) =
    sumList (xs.map f) + sumList (xs.map g) := by
  induction xs with
  | nil => simp [sumList]
  | cons x rest ih =>
    simp only [List.map_cons, sumList, ih]
    omega

/-- Helper: `sumList` negates under pointwise negation. -/
theorem sumList_map_neg {α : Type} (xs : List α) (f : α → Int) :
    sumList (xs.map (fun x => -(f x))) = -sumList (xs.map f) := by
  induction xs with
  | nil => simp [sumList]
  | cons x rest ih =>
    simp only [List.map_cons, sumList, ih]
    omega

/-- Theorem 1: Cardinality of the Rademacher ensemble `{-1, +1}^d` is exactly `2^d`. -/
theorem allRademacher_length (d : Nat) : (allRademacher d).length = 2 ^ d := by
  induction d with
  | zero => rfl
  | succ k ih =>
    simp only [allRademacher, List.length_append, List.length_map, ih, Nat.pow_succ]
    omega

/-- Theorem 2: Every coordinate of a Rademacher vector squares to `1` (`z_i^2 = 1`). -/
theorem rademacher_square_one (d : Nat) :
    ∀ z ∈ allRademacher d, ∀ i, i < d → getOr0 z i * getOr0 z i = 1 := by
  induction d with
  | zero =>
    intro z _ i hi
    omega
  | succ k ih =>
    intro z hz i hi
    simp only [allRademacher, List.mem_append, List.mem_map] at hz
    rcases hz with ⟨z', hz', rfl⟩ | ⟨z', hz', rfl⟩
    · cases i with
      | zero => rfl
      | succ i' => exact ih z' hz' i' (by omega)
    · cases i with
      | zero => rfl
      | succ i' => exact ih z' hz' i' (by omega)

/-- Theorem 3: Zero mean of every Rademacher coordinate: `sum_{z} z_i = 0`. -/
theorem sum_rademacher_coord_zero (d i : Nat) (hi : i < d) :
    sumList ((allRademacher d).map (fun z => getOr0 z i)) = 0 := by
  induction d generalizing i with
  | zero => omega
  | succ k ih =>
    simp only [allRademacher, List.map_append, sumList_append, List.map_map]
    cases i with
    | zero =>
      have h1 : (fun z => getOr0 ((1 : Int) :: z) 0) = (fun _ => (1 : Int)) := rfl
      have h2 : (fun z => getOr0 ((-1 : Int) :: z) 0) = (fun _ => (-1 : Int)) := rfl
      change sumList ((allRademacher k).map (fun _ => (1 : Int))) +
             sumList ((allRademacher k).map (fun _ => (-1 : Int))) = 0
      rw [sumList_map_const, sumList_map_const]
      omega
    | succ i' =>
      have hih := ih i' (by omega)
      change sumList ((allRademacher k).map (fun z => getOr0 z i')) +
             sumList ((allRademacher k).map (fun z => getOr0 z i')) = 0
      rw [hih]
      omega

/-- Theorem 4: Diagonal Rademacher expectation: `sum_{z} z_i * z_i = 2^d`. -/
theorem sum_rademacher_diag_exact (d i : Nat) (hi : i < d) :
    sumList ((allRademacher d).map (fun z => getOr0 z i * getOr0 z i)) = Int.ofNat (2 ^ d) := by
  have hsq : ∀ z ∈ allRademacher d, getOr0 z i * getOr0 z i = 1 :=
    fun z hz => rademacher_square_one d z hz i hi
  have hmap : (allRademacher d).map (fun z => getOr0 z i * getOr0 z i) =
              (allRademacher d).map (fun _ => (1 : Int)) := by
    exact List.map_congr_left hsq
  rw [hmap, sumList_map_const, allRademacher_length]
  omega

/-- Theorem 5: Exact off-diagonal Rademacher cancellation: `i != j -> sum_{z} z_i * z_j = 0`. -/
theorem sum_rademacher_offdiag_zero (d i j : Nat) (hi : i < d) (hj : j < d) (hne : i ≠ j) :
    sumList ((allRademacher d).map (fun z => getOr0 z i * getOr0 z j)) = 0 := by
  induction d generalizing i j with
  | zero => omega
  | succ k ih =>
    simp only [allRademacher, List.map_append, sumList_append, List.map_map]
    cases i with
    | zero =>
      cases j with
      | zero => omega
      | succ j' =>
        have h1 : sumList ((allRademacher k).map (fun z => (1 : Int) * getOr0 z j')) =
                  sumList ((allRademacher k).map (fun z => getOr0 z j')) := by
          congr 1; exact List.map_congr_left (fun z _ => Int.one_mul _)
        have h2 : sumList ((allRademacher k).map (fun z => (-1 : Int) * getOr0 z j')) =
                  -sumList ((allRademacher k).map (fun z => getOr0 z j')) := by
          have hc : (allRademacher k).map (fun z => (-1 : Int) * getOr0 z j') =
                    (allRademacher k).map (fun z => -(getOr0 z j')) := by
            exact List.map_congr_left (fun z _ => by omega)
          rw [hc, sumList_map_neg]
        change sumList ((allRademacher k).map (fun z => (1 : Int) * getOr0 z j')) +
               sumList ((allRademacher k).map (fun z => (-1 : Int) * getOr0 z j')) = 0
        rw [h1, h2]
        omega
    | succ i' =>
      cases j with
      | zero =>
        have h1 : sumList ((allRademacher k).map (fun z => getOr0 z i' * (1 : Int))) =
                  sumList ((allRademacher k).map (fun z => getOr0 z i')) := by
          congr 1; exact List.map_congr_left (fun z _ => Int.mul_one _)
        have h2 : sumList ((allRademacher k).map (fun z => getOr0 z i' * (-1 : Int))) =
                  -sumList ((allRademacher k).map (fun z => getOr0 z i')) := by
          have hc : (allRademacher k).map (fun z => getOr0 z i' * (-1 : Int)) =
                    (allRademacher k).map (fun z => -(getOr0 z i')) := by
            exact List.map_congr_left (fun z _ => by omega)
          rw [hc, sumList_map_neg]
        change sumList ((allRademacher k).map (fun z => getOr0 z i' * (1 : Int))) +
               sumList ((allRademacher k).map (fun z => getOr0 z i' * (-1 : Int))) = 0
        rw [h1, h2]
        omega
      | succ j' =>
        have hih := ih i' j' (by omega) (by omega) (by omega)
        change sumList ((allRademacher k).map (fun z => getOr0 z i' * getOr0 z j')) +
               sumList ((allRademacher k).map (fun z => getOr0 z i' * getOr0 z j')) = 0
        rw [hih]
        omega

/-- Theorem 6: Exact Hutchinson Diagonal Hessian Unbiasedness for arbitrary dimension `d`
    and arbitrary Hessian row `row`:
    `sum_{z in {-1,+1}^d} z_i * (H z)_i = 2^d * H_{ii}`. -/
theorem hutchinson_unbiased_row_exact (d i : Nat) (row : List Int)
    (hlen : row.length = d) (hi : i < d) :
    sumList ((allRademacher d).map (fun z => getOr0 z i * dot row z)) =
    Int.ofNat (2 ^ d) * getOr0 row i := by
  induction d generalizing i row with
  | zero => omega
  | succ k ih =>
    cases row with
    | nil => simp at hlen
    | cons h0 rest =>
      simp only [List.length_cons] at hlen
      simp only [allRademacher, List.map_append, sumList_append, List.map_map]
      cases i with
      | zero =>
        change sumList ((allRademacher k).map (fun z => (1 : Int) * (h0 * 1 + dot rest z))) +
               sumList ((allRademacher k).map (fun z => (-1 : Int) * (h0 * (-1) + dot rest z))) =
               Int.ofNat (2 ^ (k + 1)) * h0
        have ha : (allRademacher k).map (fun z => (1 : Int) * (h0 * 1 + dot rest z)) =
                  (allRademacher k).map (fun z => h0 + dot rest z) :=
          List.map_congr_left (fun z _ => by omega)
        have hb : (allRademacher k).map (fun z => (-1 : Int) * (h0 * (-1) + dot rest z)) =
                  (allRademacher k).map (fun z => h0 + -(dot rest z)) :=
          List.map_congr_left (fun z _ => by omega)
        rw [ha, hb, sumList_map_add, sumList_map_add, sumList_map_const, sumList_map_neg,
            allRademacher_length]
        have hpow : Int.ofNat (2 ^ (k + 1)) = Int.ofNat (2 ^ k) + Int.ofNat (2 ^ k) := by
          rw [Nat.pow_succ, Nat.mul_two]; rfl
        rw [hpow, Int.add_mul]
        omega
      | succ i' =>
        change sumList ((allRademacher k).map (fun z => getOr0 z i' * (h0 * 1 + dot rest z))) +
               sumList ((allRademacher k).map (fun z => getOr0 z i' * (h0 * (-1) + dot rest z))) =
               Int.ofNat (2 ^ (k + 1)) * getOr0 rest i'
        have ha : (allRademacher k).map (fun z => getOr0 z i' * (h0 * 1 + dot rest z)) =
                  (allRademacher k).map (fun z => getOr0 z i' * h0 + getOr0 z i' * dot rest z) :=
          List.map_congr_left (fun z _ => by rw [Int.mul_one, Int.mul_add])
        have hb : (allRademacher k).map (fun z => getOr0 z i' * (h0 * (-1) + dot rest z)) =
                  (allRademacher k).map (fun z => -(getOr0 z i' * h0) + getOr0 z i' * dot rest z) :=
          List.map_congr_left (fun z _ => by
            rw [Int.mul_add]
            have hm : getOr0 z i' * (h0 * (-1)) = -(getOr0 z i' * h0) := by
              rw [← Int.mul_assoc]; omega
            rw [hm])
        rw [ha, hb, sumList_map_add, sumList_map_add, sumList_map_neg]
        have hih := ih i' rest (by omega) (by omega)
        rw [hih]
        have hpow : Int.ofNat (2 ^ (k + 1)) = Int.ofNat (2 ^ k) + Int.ofNat (2 ^ k) := by
          rw [Nat.pow_succ, Nat.mul_two]; rfl
        rw [hpow, Int.add_mul]
        omega

/-- Theorem 7: On a pure diagonal Hessian row (all off-diagonals 0), EVERY single Rademacher
    probe recovers `H_{ii}` with ZERO variance (`z_i * (H_{ii} * z_i) = H_{ii}`). -/
theorem rademacher_zero_variance_on_diagonal (d i : Nat) (hii : Int) (z : List Int)
    (hz : z ∈ allRademacher d) (hi : i < d) :
    getOr0 z i * (hii * getOr0 z i) = hii := by
  have hsq : getOr0 z i * getOr0 z i = 1 := rademacher_square_one d z hz i hi
  rw [Int.mul_comm hii (getOr0 z i), ← Int.mul_assoc, hsq, Int.one_mul]

/-- Theorem 8: Sophia elementwise clipping upper bound `clip(u, -rho, rho) <= rho`. -/
theorem clip_upper_bound (u rho : Int) (hr : 0 ≤ rho) :
    clipInt u rho ≤ rho := by
  unfold clipInt
  split
  · omega
  · split <;> omega

/-- Theorem 9: Sophia elementwise clipping lower bound `-rho <= clip(u, -rho, rho)`. -/
theorem clip_lower_bound (u rho : Int) (hr : 0 ≤ rho) :
    -rho ≤ clipInt u rho := by
  unfold clipInt
  split
  · omega
  · split <;> omega

/-- Theorem 10: Sophia elementwise clipping absolute bound `|clip(u, -rho, rho)| <= rho`. -/
theorem clip_abs_bounded (u rho : Int) (hr : 0 ≤ rho) :
    absInt (clipInt u rho) ≤ rho := by
  have hlo := clip_lower_bound u rho hr
  have hhi := clip_upper_bound u rho hr
  unfold absInt
  split <;> omega

/-- Theorem 11: Clipping preserves well-conditioned Newton steps inside `[-rho, rho]`. -/
theorem clip_preserves_in_range (u rho : Int) (hlo : -rho ≤ u) (hhi : u ≤ rho) :
    clipInt u rho = u := by
  unfold clipInt
  split
  · omega
  · split <;> omega

/-- Theorem 12: Clipping is idempotent: `clip(clip(u, rho), rho) = clip(u, rho)`. -/
theorem clip_idempotent (u rho : Int) (hr : 0 ≤ rho) :
    clipInt (clipInt u rho) rho = clipInt u rho :=
  clip_preserves_in_range (clipInt u rho) rho
    (clip_lower_bound u rho hr) (clip_upper_bound u rho hr)

/-- Theorem 13: Curvature floor `max(h, eps)` is strictly positive even under negative
    curvature / saddle points (`h <= 0`). -/
theorem curvature_floor_strictly_positive (h eps : Int) (heps : 0 < eps) :
    0 < curvFloor h eps := by
  unfold curvFloor
  split <;> omega

/-- Theorem 14: Exact HVP Complexity Collapse — `k` Hutchinson probes vs `d` exact diagonal
    extractions, compounded with periodic refresh every `T` steps over `S` refresh cycles:
    `k * S < d * (S * T)` whenever `k < d`, `1 <= T`, `0 < S`. -/
theorem sophia_amortized_hvp_collapse (k d T S : Nat)
    (hkd : k < d) (hT : 1 ≤ T) (hS : 0 < S) :
    k * S < d * (S * T) := by
  have h1 : k * S < d * S := Nat.mul_lt_mul_of_pos_right hkd hS
  have h2 : S ≤ S * T := Nat.le_mul_of_pos_right S (by omega)
  have h3 : d * S ≤ d * (S * T) := Nat.mul_le_mul_left d h2
  exact Nat.lt_of_lt_of_le h1 h3

end SophiaHutchinson
