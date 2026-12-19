/-
  Formal Lean 4 Proofs for Kuhn-Munkres (Hungarian) O(N^3) Optimal Bipartite Assignment
  Pure Lean 4 Core (`Init` only — NO Mathlib, NO `sorry`, NO custom `axiom`).

  Proves:
    1. Finite sum algebra (additivity, subtraction, constant, monotonicity, point update, transposition, arbitrary permutation invariance)
    2. Weak LP Duality Certificate: sum_i u_i + sum_j v_j <= sum_i c_{i, pi(i)} for ALL permutations pi
    3. Strong LP Duality & Complementary Slackness: tight duals certify global optimality over all N! permutations
    4. Exact Row-Shift and Column-Shift Cost Invariance
    5. Kuhn-Munkres Primal-Dual Potential Update Feasibility Preservation
    6. Exponential Complexity Collapse: N^3 < N! for all N >= 6
-/

namespace HungarianAssignment

/-- Recursive finite sum over `Fin n -> Int`. -/
def sumFin : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFin n (fun i => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

/-- Pointwise update of a function on `Fin n`. -/
def update {n : Nat} (f : Fin n → Int) (k : Fin n) (val : Int) : Fin n → Int :=
  fun i => if i = k then val else f i

/-- Transposition (swap) on `Fin n`. -/
def swap {n : Nat} (a b : Fin n) : Fin n → Fin n :=
  fun i => if i = a then b else if i = b then a else i

/-- Bijection (permutation) on `Fin n`. -/
structure Perm (n : Nat) where
  toFun : Fin n → Fin n
  invFun : Fin n → Fin n
  left_inv : ∀ i, invFun (toFun i) = i
  right_inv : ∀ j, toFun (invFun j) = j

/-- Total assignment cost of permutation `pi` on cost matrix `c`. -/
def assignCost {n : Nat} (c : Fin n → Fin n → Int) (pi : Perm n) : Int :=
  sumFin n (fun i => c i (pi.toFun i))

/-- Dual feasibility predicate: u_i + v_j <= c_{i, j} for all i, j. -/
def DualFeasible {n : Nat} (c : Fin n → Fin n → Int) (u v : Fin n → Int) : Prop :=
  ∀ i j, u i + v j ≤ c i j

/-- Complementary slackness predicate: u_i + v_{pi(i)} = c_{i, pi(i)} for all i. -/
def ComplementarySlack {n : Nat} (c : Fin n → Fin n → Int) (u v : Fin n → Int) (pi : Perm n) : Prop :=
  ∀ i, u i + v (pi.toFun i) = c i (pi.toFun i)

/-- Factorial function on `Nat`. -/
def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

-- ============================================================================
-- Section 1: Finite Sum Algebra & Permutation Invariance
-- ============================================================================

theorem sumFin_add : ∀ (n : Nat) (f g : Fin n → Int),
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g
  | 0, _, _ => rfl
  | n + 1, f, g => by
    simp only [sumFin]
    rw [sumFin_add n]
    omega

theorem sumFin_sub : ∀ (n : Nat) (f g : Fin n → Int),
    sumFin n (fun i => f i - g i) = sumFin n f - sumFin n g
  | 0, _, _ => rfl
  | n + 1, f, g => by
    simp only [sumFin]
    rw [sumFin_sub n]
    omega

theorem sumFin_const : ∀ (n : Nat) (k : Int),
    sumFin n (fun _ => k) = (n : Int) * k
  | 0, k => by simp [sumFin]
  | n + 1, k => by
    simp only [sumFin]
    rw [sumFin_const n k]
    have h : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
    rw [h, Int.add_mul, Int.one_mul]

theorem sumFin_mono : ∀ (n : Nat) (f g : Fin n → Int),
    (∀ i, f i ≤ g i) → sumFin n f ≤ sumFin n g
  | 0, _, _, _ => Int.le_refl 0
  | n + 1, f, g, h => by
    simp only [sumFin]
    have ih := sumFin_mono n (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc)
    have hl := h ⟨n, Nat.lt_succ_self n⟩
    omega

theorem sumFin_congr : ∀ (n : Nat) (f g : Fin n → Int),
    (∀ i, f i = g i) → sumFin n f = sumFin n g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
    simp only [sumFin]
    rw [sumFin_congr n (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc),
        h ⟨n, Nat.lt_succ_self n⟩]

theorem sumFin_update : ∀ (n : Nat) (f : Fin n → Int) (k : Fin n) (val : Int),
    sumFin n (update f k val) = sumFin n f - f k + val
  | 0, _, k, _ => Fin.elim0 k
  | n + 1, f, k, val => by
    simp only [sumFin]
    by_cases hk : k.val < n
    · let k' : Fin n := ⟨k.val, hk⟩
      have hlast : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) ≠ k := by
        intro heq
        have : n = k.val := congrArg Fin.val heq
        omega
      have hcast : ∀ i : Fin n, update f k val i.castSucc = update (fun x : Fin n => f x.castSucc) k' val i := by
        intro i
        unfold update
        by_cases hi : i.castSucc = k
        · have hik : i = k' := Fin.ext (show i.val = k.val from congrArg Fin.val hi)
          split <;> simp_all
        · have hik : i ≠ k' := by
            intro h'
            apply hi
            exact Fin.ext (show i.val = k.val from congrArg Fin.val h')
          split <;> simp_all
      have h1 := sumFin_congr n _ _ hcast
      rw [h1, sumFin_update n (fun x => f x.castSucc) k' val]
      have hfk : f k'.castSucc = f k := congrArg f (Fin.ext rfl)
      simp only [update, hlast, ite_false]
      omega
    · have hklt : k.val < n + 1 := k.isLt
      have hkeq : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext (show k.val = n by omega)
      subst hkeq
      have hcast : ∀ i : Fin n, update f ⟨n, Nat.lt_succ_self n⟩ val i.castSucc = f i.castSucc := by
        intro i
        have hne : i.castSucc ≠ ⟨n, Nat.lt_succ_self n⟩ := by
          intro heq
          have : i.val = n := congrArg Fin.val heq
          omega
        simp [update, hne]
      rw [sumFin_congr n _ _ hcast]
      simp only [update, ite_true]
      omega

private theorem swap_involutive {n : Nat} (a b x : Fin n) :
    swap a b (swap a b x) = x := by
  unfold swap
  by_cases hxa : x = a <;> by_cases hxb : x = b <;> by_cases hab : a = b <;> simp_all

theorem sumFin_swap (n : Nat) (f : Fin n → Int) (a b : Fin n) :
    sumFin n (fun i => f (swap a b i)) = sumFin n f := by
  by_cases hab : a = b
  · subst hab
    apply sumFin_congr
    intro i
    simp only [swap]
    split <;> simp_all
  · have hstep : ∀ i : Fin n, f (swap a b i) = update (update f a (f b)) b (f a) i := by
      intro i
      unfold swap update
      by_cases hia : i = a <;> by_cases hib : i = b <;> simp_all
    rw [sumFin_congr n _ _ hstep]
    rw [sumFin_update n (update f a (f b)) b (f a)]
    rw [sumFin_update n f a (f b)]
    have hba : b ≠ a := Ne.symm hab
    simp only [update, hba, ite_false]
    omega

/-- Helper: restrict a permutation on `Fin (n + 1)` that fixes `last` to `Perm n`. -/
private def restrictPerm {n : Nat} (pi : Perm (n + 1))
    (hfix : pi.toFun ⟨n, Nat.lt_succ_self n⟩ = ⟨n, Nat.lt_succ_self n⟩) : Perm n where
  toFun i :=
    let j := pi.toFun i.castSucc
    have hj : j.val < n := by
      have hne : j ≠ ⟨n, Nat.lt_succ_self n⟩ := by
        intro heq
        have h1 : pi.invFun j = pi.invFun ⟨n, Nat.lt_succ_self n⟩ := congrArg pi.invFun heq
        rw [pi.left_inv] at h1
        have h2 : pi.invFun ⟨n, Nat.lt_succ_self n⟩ = ⟨n, Nat.lt_succ_self n⟩ := by
          have := congrArg pi.invFun hfix
          rw [pi.left_inv] at this
          exact this.symm
        rw [h2] at h1
        have : i.val = n := congrArg Fin.val h1
        omega
      have : j.val ≠ n := fun hv => hne (Fin.ext hv)
      omega
    ⟨j.val, hj⟩
  invFun j :=
    let i := pi.invFun j.castSucc
    have hi : i.val < n := by
      have hne : i ≠ ⟨n, Nat.lt_succ_self n⟩ := by
        intro heq
        have h1 : pi.toFun i = pi.toFun ⟨n, Nat.lt_succ_self n⟩ := congrArg pi.toFun heq
        rw [pi.right_inv, hfix] at h1
        have : j.val = n := congrArg Fin.val h1
        omega
      have : i.val ≠ n := fun hv => hne (Fin.ext hv)
      omega
    ⟨i.val, hi⟩
  left_inv i := by
    apply Fin.ext
    change (pi.invFun (pi.toFun i.castSucc)).val = i.val
    rw [pi.left_inv]
    rfl
  right_inv j := by
    apply Fin.ext
    change (pi.toFun (pi.invFun j.castSucc)).val = j.val
    rw [pi.right_inv]
    rfl

/-- Helper: compose a permutation with a transposition on the right. -/
private def compSwapRight {n : Nat} (pi : Perm n) (a b : Fin n) : Perm n where
  toFun i := pi.toFun (swap a b i)
  invFun j := swap a b (pi.invFun j)
  left_inv i := by
    rw [pi.left_inv, swap_involutive]
  right_inv j := by
    rw [swap_involutive, pi.right_inv]

/-- Invariance of `sumFin` under ANY permutation `pi : Perm n`. -/
theorem sumFin_perm : ∀ (n : Nat) (v : Fin n → Int) (pi : Perm n),
    sumFin n (fun i => v (pi.toFun i)) = sumFin n v
  | 0, _, _ => rfl
  | n + 1, v, pi => by
    let last : Fin (n + 1) := ⟨n, Nat.lt_succ_self n⟩
    let k := pi.invFun last
    let pi' := compSwapRight pi k last
    have hfix : pi'.toFun last = last := by
      change pi.toFun (swap k last last) = last
      have hswlast : swap k last last = k := by
        unfold swap
        by_cases hkl : last = k <;> simp [hkl]
      rw [hswlast]
      exact pi.right_inv last
    have hsw : sumFin (n + 1) (fun i => v (pi.toFun i)) =
        sumFin (n + 1) (fun i => v (pi'.toFun i)) := by
      exact (sumFin_swap (n + 1) (fun i => v (pi.toFun i)) k last).symm
    rw [hsw]
    simp only [sumFin]
    rw [hfix]
    let rho := restrictPerm pi' hfix
    have hcast : ∀ i : Fin n, v (pi'.toFun i.castSucc) = v (rho.toFun i).castSucc := by
      intro i
      apply congrArg v
      apply Fin.ext
      rfl
    rw [sumFin_congr n _ _ hcast]
    rw [sumFin_perm n (fun i => v i.castSucc) rho]

-- ============================================================================
-- Section 2: Weak & Strong LP Duality Certificates for Bipartite Assignment
-- ============================================================================

/-- Weak LP Duality: for ANY dual-feasible potentials (u, v) and ANY permutation pi,
    sum_i u_i + sum_j v_j <= sum_i c_{i, pi(i)}. -/
theorem weak_duality_certificate {n : Nat} (c : Fin n → Fin n → Int) (u v : Fin n → Int)
    (hfeas : DualFeasible c u v) (pi : Perm n) :
    sumFin n u + sumFin n v ≤ assignCost c pi := by
  unfold assignCost
  rw [← sumFin_perm n v pi, ← sumFin_add n u (fun i => v (pi.toFun i))]
  exact sumFin_mono n _ _ (fun i => hfeas i (pi.toFun i))

/-- Zero Duality Gap: under complementary slackness, dual objective equals primal cost exactly. -/
theorem strong_duality_certificate_eq {n : Nat} (c : Fin n → Fin n → Int) (u v : Fin n → Int)
    (pi : Perm n) (hslack : ComplementarySlack c u v pi) :
    sumFin n u + sumFin n v = assignCost c pi := by
  unfold assignCost
  rw [← sumFin_perm n v pi, ← sumFin_add n u (fun i => v (pi.toFun i))]
  exact sumFin_congr n _ _ (fun i => hslack i)

/-- Complementary Slackness Strong Optimality: if (u, v) is dual-feasible and tight on pi,
    then pi is GLOBALLY optimal over ALL n! permutations sigma. -/
theorem complementary_slackness_strong_optimality {n : Nat} (c : Fin n → Fin n → Int)
    (u v : Fin n → Int) (pi : Perm n)
    (hfeas : DualFeasible c u v) (hslack : ComplementarySlack c u v pi) :
    ∀ sigma : Perm n, assignCost c pi ≤ assignCost c sigma := by
  intro sigma
  rw [← strong_duality_certificate_eq c u v pi hslack]
  exact weak_duality_certificate c u v hfeas sigma

-- ============================================================================
-- Section 3: Cost-Shift Invariance & Primal-Dual Potential Update Feasibility
-- ============================================================================

/-- Row-shift cost identity: subtracting `delta` from row `r` reduces every permutation's cost by `delta`. -/
theorem row_shift_cost_identity {n : Nat} (c : Fin n → Fin n → Int) (r : Fin n) (delta : Int)
    (pi : Perm n) :
    assignCost (fun i j => if i = r then c i j - delta else c i j) pi = assignCost c pi - delta := by
  unfold assignCost
  have heq : ∀ i : Fin n,
      (if i = r then c i (pi.toFun i) - delta else c i (pi.toFun i)) =
      update (fun x => c x (pi.toFun x)) r (c r (pi.toFun r) - delta) i := by
    intro i
    by_cases h : i = r
    · subst h; simp [update]
    · simp [update, h]
  rw [sumFin_congr n _ _ heq, sumFin_update]
  omega

/-- Row-shift optimality invariance: optimal permutations are identical before and after shifting any row. -/
theorem row_shift_invariance {n : Nat} (c : Fin n → Fin n → Int) (r : Fin n) (delta : Int)
    (pi sigma : Perm n) :
    assignCost (fun i j => if i = r then c i j - delta else c i j) pi ≤
      assignCost (fun i j => if i = r then c i j - delta else c i j) sigma ↔
    assignCost c pi ≤ assignCost c sigma := by
  rw [row_shift_cost_identity, row_shift_cost_identity]
  omega

/-- Column-shift cost identity: subtracting `delta` from column `k` reduces every permutation's cost by `delta`. -/
theorem col_shift_cost_identity {n : Nat} (c : Fin n → Fin n → Int) (k : Fin n) (delta : Int)
    (pi : Perm n) :
    assignCost (fun i j => if j = k then c i j - delta else c i j) pi = assignCost c pi - delta := by
  unfold assignCost
  let r := pi.invFun k
  have heq : ∀ i : Fin n,
      (if pi.toFun i = k then c i (pi.toFun i) - delta else c i (pi.toFun i)) =
      update (fun x => c x (pi.toFun x)) r (c r (pi.toFun r) - delta) i := by
    intro i
    simp only [update]
    by_cases h : i = r
    · subst h
      have htk : pi.toFun r = k := pi.right_inv k
      simp [htk]
    · have htk : pi.toFun i ≠ k := by
        intro heq'
        apply h
        have := congrArg pi.invFun heq'
        rw [pi.left_inv] at this
        exact this
      simp [h, htk]
  rw [sumFin_congr n _ _ heq, sumFin_update]
  omega

/-- Column-shift optimality invariance: optimal permutations are identical before and after shifting any column. -/
theorem col_shift_invariance {n : Nat} (c : Fin n → Fin n → Int) (k : Fin n) (delta : Int)
    (pi sigma : Perm n) :
    assignCost (fun i j => if j = k then c i j - delta else c i j) pi ≤
      assignCost (fun i j => if j = k then c i j - delta else c i j) sigma ↔
    assignCost c pi ≤ assignCost c sigma := by
  rw [col_shift_cost_identity, col_shift_cost_identity]
  omega

/-- Kuhn-Munkres primal-dual potential update preserves dual feasibility everywhere. -/
theorem potential_update_preserves_feasibility {n : Nat} (c : Fin n → Fin n → Int)
    (u v : Fin n → Int) (S T : Fin n → Bool) (delta : Int)
    (hfeas : DualFeasible c u v)
    (hdelta_nonneg : 0 ≤ delta)
    (hdelta_slack : ∀ i j, S i = true → T j = false → delta ≤ c i j - u i - v j) :
    DualFeasible c
      (fun i => if S i then u i + delta else u i)
      (fun j => if T j then v j - delta else v j) := by
  intro i j
  have hij := hfeas i j
  cases hSi : S i <;> cases hTj : T j
  · simp only [hSi, hTj, Bool.false_eq_true, ite_false]; exact hij
  · simp only [hSi, hTj, Bool.false_eq_true, ite_false, ite_true]; omega
  · simp only [hSi, hTj, Bool.false_eq_true, ite_false, ite_true]
    have hsl := hdelta_slack i j hSi hTj
    omega
  · simp only [hSi, hTj, ite_true]; omega

-- ============================================================================
-- Section 4: Exponential Complexity Collapse (N^3 < N! for all N >= 6)
-- ============================================================================

/-- For all n >= 6, cubic Hungarian work n^3 is strictly less than brute-force n!. -/
theorem cubic_beats_factorial : ∀ n : Nat, 6 ≤ n → n * n * n < fact n := by
  intro n hn
  induction n with
  | zero => omega
  | succ m ih =>
    by_cases hm : m = 5
    · subst hm
      decide
    · have hm6 : 6 ≤ m := by omega
      have hih : m * m * m < fact m := ih hm6
      simp only [fact]
      have hsq : (m + 1) * (m + 1) ≤ m * m * m := by
        have h1 : 6 * (m * m) ≤ m * m * m := by
          have := Nat.mul_le_mul_right (m * m) hm6
          simpa [Nat.mul_assoc] using this
        have h2 : (m + 1) * (m + 1) = m * m + 2 * m + 1 := by
          rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
          omega
        have h3 : 2 * m + 1 ≤ 5 * (m * m) := by
          have hmm : m ≤ m * m := Nat.le_mul_of_pos_right m (by omega)
          omega
        omega
      have hmul1 : (m + 1) * ((m + 1) * (m + 1)) ≤ (m + 1) * (m * m * m) :=
        Nat.mul_le_mul_left (m + 1) hsq
      have hmul2 : (m + 1) * (m * m * m) < (m + 1) * fact m :=
        Nat.mul_lt_mul_of_pos_left hih (by omega)
      have hassoc : (m + 1) * (m + 1) * (m + 1) = (m + 1) * ((m + 1) * (m + 1)) := by
        rw [Nat.mul_assoc]
      omega

end HungarianAssignment
