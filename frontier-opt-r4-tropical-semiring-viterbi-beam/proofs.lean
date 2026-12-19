/-
  Tropical Semiring (Int ∪ {+∞}, min, +), Tropical Matrix Product Associativity,
  Repeated Matrix Squaring, and Admissible Pruning Bounds.

  Pure Lean 4 (`Init` only). Zero `import Mathlib`, zero `sorry`, zero custom `axiom`s.
-/

namespace TropicalSemiring

/-- Tropical semiring carrier: `inf` is +∞ (additive identity / impossible path),
    `finite z` is a finite path cost (negative log-likelihood or edge weight). -/
inductive Trop where
  | inf : Trop
  | finite : Int → Trop
  deriving DecidableEq, Repr

/-- Tropical addition: `min(a, b)` with `+∞` as identity. -/
def tAdd : Trop → Trop → Trop
  | Trop.inf, b => b
  | a, Trop.inf => a
  | Trop.finite x, Trop.finite y => Trop.finite (min x y)

/-- Tropical multiplication: `a + b` with `0` as identity and `+∞` as annihilator. -/
def tMul : Trop → Trop → Trop
  | Trop.inf, _ => Trop.inf
  | _, Trop.inf => Trop.inf
  | Trop.finite x, Trop.finite y => Trop.finite (x + y)

def tZero : Trop := Trop.inf
def tOne : Trop := Trop.finite 0

/-! ### Part 1: Full Tropical Semiring Axioms -/

theorem tAdd_inf_left (a : Trop) : tAdd Trop.inf a = a := by
  cases a <;> rfl

theorem tAdd_inf_right (a : Trop) : tAdd a Trop.inf = a := by
  cases a <;> rfl

theorem tAdd_comm (a b : Trop) : tAdd a b = tAdd b a := by
  cases a <;> cases b <;> simp [tAdd]
  omega

theorem tAdd_assoc (a b c : Trop) : tAdd (tAdd a b) c = tAdd a (tAdd b c) := by
  cases a <;> cases b <;> cases c <;> simp [tAdd]

theorem tAdd_idem (a : Trop) : tAdd a a = a := by
  cases a <;> simp [tAdd]

theorem tMul_zero_left (a : Trop) : tMul tOne a = a := by
  cases a <;> simp [tMul, tOne]

theorem tMul_zero_right (a : Trop) : tMul a tOne = a := by
  cases a <;> simp [tMul, tOne]

theorem tMul_inf_left (a : Trop) : tMul Trop.inf a = Trop.inf := by
  cases a <;> rfl

theorem tMul_inf_right (a : Trop) : tMul a Trop.inf = Trop.inf := by
  cases a <;> rfl

theorem tMul_comm (a b : Trop) : tMul a b = tMul b a := by
  cases a <;> cases b <;> simp [tMul]
  omega

theorem tMul_assoc (a b c : Trop) : tMul (tMul a b) c = tMul a (tMul b c) := by
  cases a <;> cases b <;> cases c <;> simp [tMul]
  omega

theorem tMul_tAdd_left (a b c : Trop) :
    tMul a (tAdd b c) = tAdd (tMul a b) (tMul a c) := by
  cases a <;> cases b <;> cases c <;> simp [tAdd, tMul]

theorem tMul_tAdd_right (a b c : Trop) :
    tMul (tAdd a b) c = tAdd (tMul a c) (tMul b c) := by
  cases a <;> cases b <;> cases c <;> simp [tAdd, tMul]

/-! ### Part 2: Finite Tropical Sums and Matrix-Product Associativity -/

/-- Finite tropical sum (`min` over `Fin n`). -/
def tSum : (n : Nat) → (Fin n → Trop) → Trop
  | 0, _ => Trop.inf
  | n + 1, f => tAdd (f 0) (tSum n (fun i => f i.succ))

theorem tSum_congr {n : Nat} {f g : Fin n → Trop} (h : ∀ i, f i = g i) :
    tSum n f = tSum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [tSum, h 0]
    rw [ih (fun i => h i.succ)]

theorem tSum_const_inf (n : Nat) : tSum n (fun _ => Trop.inf) = Trop.inf := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [tSum, ih, tAdd_inf_left]

theorem tSum_tAdd (n : Nat) (f g : Fin n → Trop) :
    tSum n (fun i => tAdd (f i) (g i)) = tAdd (tSum n f) (tSum n g) := by
  induction n with
  | zero => simp [tSum, tAdd]
  | succ n ih =>
    simp only [tSum, ih]
    rw [← tAdd_assoc, tAdd_assoc (f 0),
        tAdd_comm (g 0) (tSum n (fun i => f i.succ)),
        ← tAdd_assoc, tAdd_assoc]

theorem tMul_tSum_left (n : Nat) (a : Trop) (f : Fin n → Trop) :
    tMul a (tSum n f) = tSum n (fun i => tMul a (f i)) := by
  induction n with
  | zero => simp [tSum, tMul_inf_right]
  | succ n ih =>
    simp only [tSum, tMul_tAdd_left, ih]

theorem tMul_tSum_right (n : Nat) (f : Fin n → Trop) (b : Trop) :
    tMul (tSum n f) b = tSum n (fun i => tMul (f i) b) := by
  induction n with
  | zero => simp [tSum, tMul_inf_left]
  | succ n ih =>
    simp only [tSum, tMul_tAdd_right, ih]

theorem tSum_comm (m n : Nat) (f : Fin m → Fin n → Trop) :
    tSum m (fun i => tSum n (fun j => f i j)) =
    tSum n (fun j => tSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [tSum]
    exact (tSum_const_inf n).symm
  | succ m ih =>
    simp only [tSum, ih]
    exact (tSum_tAdd n (fun j => f 0 j)
                       (fun j => tSum m (fun i => f i.succ j))).symm

/-- Square `n × n` matrix over the Tropical Semiring. -/
abbrev TMat (n : Nat) := Fin n → Fin n → Trop

/-- Tropical matrix multiplication `(A ⊗ B)_{i,l} = min_k (A_{i,k} + B_{k,l})`. -/
def tMatMul {n : Nat} (A B : TMat n) : TMat n :=
  fun i l => tSum n (fun k => tMul (A i k) (B k l))

/-- Tropical identity matrix: `0` on the diagonal, `+∞` off-diagonal. -/
def tMatId (n : Nat) : TMat n :=
  fun i j => if i = j then tOne else Trop.inf

/-- **Core Algebraic Theorem:** Tropical matrix multiplication is associative.
    This justifies balanced binary-tree parallel reduction (`O(log T)` depth)
    and repeated tropical matrix squaring. -/
theorem tMatMul_assoc {n : Nat} (A B C : TMat n) :
    tMatMul (tMatMul A B) C = tMatMul A (tMatMul B C) := by
  funext i l
  simp only [tMatMul]
  calc
    tSum n (fun k => tMul (tSum n (fun j => tMul (A i j) (B j k))) (C k l))
        = tSum n (fun k => tSum n (fun j => tMul (tMul (A i j) (B j k)) (C k l))) := by
            apply tSum_congr; intro k; exact tMul_tSum_right n _ _
    _   = tSum n (fun j => tSum n (fun k => tMul (tMul (A i j) (B j k)) (C k l))) := by
            exact tSum_comm n n _
    _   = tSum n (fun j => tSum n (fun k => tMul (A i j) (tMul (B j k) (C k l)))) := by
            apply tSum_congr; intro j; apply tSum_congr; intro k; exact tMul_assoc _ _ _
    _   = tSum n (fun j => tMul (A i j) (tSum n (fun k => tMul (B j k) (C k l)))) := by
            apply tSum_congr; intro j; exact (tMul_tSum_left n _ _).symm

/-! ### Part 3: Repeated Tropical Matrix Squaring & Prefix-Memoized Pruning -/

/-- Tropical matrix exponentiation `A^k`. -/
def tMatPow {n : Nat} (A : TMat n) : Nat → TMat n
  | 0 => tMatId n
  | k + 1 => tMatMul A (tMatPow A k)

theorem tMatMul_id_left {n : Nat} (A : TMat n) : tMatMul (tMatId n) A = A := by
  funext i j
  simp only [tMatMul, tMatId]
  have hsingle : ∀ (m : Nat) (target : Fin m) (g : Fin m → Trop),
      tSum m (fun k => tMul (if target = k then tOne else Trop.inf) (g k)) = g target := by
    intro m
    induction m with
    | zero => intro target; exact Fin.elim0 target
    | succ m ih =>
      intro target g
      cases target using Fin.cases with
      | zero =>
        simp only [tSum, ↓reduceIte, tMul_zero_left]
        have hzero : ∀ k : Fin m, tMul (if (0 : Fin (m + 1)) = k.succ then tOne else Trop.inf) (g k.succ) = Trop.inf := by
          intro k
          have hne : (0 : Fin (m + 1)) ≠ k.succ := by
            intro h
            have hv := congrArg Fin.val h
            simp at hv
          simp [hne, tMul_inf_left]
        rw [tSum_congr hzero, tSum_const_inf, tAdd_inf_right]
      | succ p =>
        simp only [tSum]
        have h0 : p.succ ≠ (0 : Fin (m + 1)) := by
          intro h
          have hv := congrArg Fin.val h
          simp at hv
        simp only [h0, ↓reduceIte, tMul_inf_left, tAdd_inf_left]
        have hstep : ∀ k : Fin m,
            tMul (if p.succ = k.succ then tOne else Trop.inf) (g k.succ) =
            tMul (if p = k then tOne else Trop.inf) (g k.succ) := by
          intro k
          by_cases hp : p = k
          · subst hp; simp
          · have hne : p.succ ≠ k.succ := by
              intro h
              apply hp
              exact Fin.ext (Nat.succ.inj (congrArg Fin.val h))
            simp [hp, hne]
        rw [tSum_congr hstep]
        exact ih p (fun k => g k.succ)
  exact hsingle n i (fun k => A k j)

/-- Exponent addition law `A^(a + b) = A^a ⊗ A^b`. -/
theorem tMatPow_add {n : Nat} (A : TMat n) (a b : Nat) :
    tMatPow A (a + b) = tMatMul (tMatPow A a) (tMatPow A b) := by
  induction a with
  | zero =>
    simp only [Nat.zero_add, tMatPow]
    exact (tMatMul_id_left (tMatPow A b)).symm
  | succ a ih =>
    rw [Nat.succ_add, tMatPow, ih, tMatPow, tMatMul_assoc]

/-- **Repeated Squaring Law:** `A^(2 * k) = A^k ⊗ A^k`, halving exponent per stage (`O(log T)` depth). -/
theorem tMatPow_two_mul {n : Nat} (A : TMat n) (k : Nat) :
    tMatPow A (2 * k) = tMatMul (tMatPow A k) (tMatPow A k) := by
  rw [Nat.two_mul, tMatPow_add]

/-- **Prefix-Memoized Dominance Pruning Soundness:**
    If trajectory prefix `c1 ≤ c2` at the same FSM state, any shared suffix `s` preserves `c1 + s ≤ c2 + s`,
    so pruning `c2` never loses the global optimum. -/
theorem prefix_dominance_pruning_sound (c1 c2 s : Int) (h : c1 ≤ c2) :
    tAdd (tMul (Trop.finite c1) (Trop.finite s)) (tMul (Trop.finite c2) (Trop.finite s)) =
    tMul (Trop.finite c1) (Trop.finite s) := by
  simp only [tMul, tAdd]
  congr 1
  omega

/-- **Admissible Lower-Bound Pruning Soundness:**
    If `g + h > best` and true remaining suffix cost `rem ≥ h`, then `g + rem > best`. -/
theorem admissible_bound_pruning_sound (g h rem best : Int) (hadm : h ≤ rem) (hcut : best < g + h) :
    best < g + rem := by
  omega

end TropicalSemiring
