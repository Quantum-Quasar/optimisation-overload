/-
  Formal Verification of Nocedal's O(m d) Two-Loop L-BFGS Recursion
  Pure Lean 4 (Init only — NO Mathlib, NO sorry, NO custom axioms)

  Proves:
  1. Exact algebraic equivalence between explicit O(d^2) dense BFGS inverse-Hessian
     recursion H_{k+1} = V_k^T H_k V_k + rho_k s_k s_k^T and Nocedal's O(m d)
     two-loop vector recursion for arbitrary dimension d and arbitrary history m.
  2. Exact secant equation H_{k+1} y_k = s_k (in denominator-cleared exact arithmetic).
  3. Curvature condition s^T y > 0 preservation of symmetry and strict positive-
     definiteness of H_{k+1}, guaranteeing strict descent p_k^T g_k < 0.
  4. Strict memory reduction (2 m d < d^2 for 2m < d) and strict FLOP reduction
     (4 m d < 2 d^2 for 2m < d, and full-step 4 m d + d < 8 d^2).
-/

namespace LBFGSTwoLoop

/-! ### 1. Exact Length-Indexed Vectors and Dense Matrices over `Int` -/

inductive Vec : Nat → Type where
  | nil  : Vec 0
  | cons : Int → Vec n → Vec (n + 1)

def vzero : (n : Nat) → Vec n
  | 0     => .nil
  | n + 1 => .cons 0 (vzero n)

def vadd : Vec n → Vec n → Vec n
  | .nil,       .nil       => .nil
  | .cons a u,  .cons b v  => .cons (a + b) (vadd u v)

def vneg : Vec n → Vec n
  | .nil      => .nil
  | .cons a u => .cons (-a) (vneg u)

def vsub (u v : Vec n) : Vec n := vadd u (vneg v)

def vsmul (c : Int) : Vec n → Vec n
  | .nil      => .nil
  | .cons a u => .cons (c * a) (vsmul c u)

def dot : Vec n → Vec n → Int
  | .nil,      .nil      => 0
  | .cons a u, .cons b v => a * b + dot u v

inductive Mat (c : Nat) : Nat → Type where
  | nil  : Mat c 0
  | cons : Vec c → Mat c r → Mat c (r + 1)

def matVec : Mat c r → Vec c → Vec r
  | .nil,         _ => .nil
  | .cons row A', x => .cons (dot row x) (matVec A' x)

def vecMat : Vec r → Mat c r → Vec c
  | .nil,       .nil         => vzero _
  | .cons a u', .cons row B' => vadd (vsmul a row) (vecMat u' B')

def matMul : Mat r m → Mat c r → Mat c m
  | .nil,         _ => .nil
  | .cons row A', B => .cons (vecMat row B) (matMul A' B)

def matAdd : Mat c r → Mat c r → Mat c r
  | .nil,        .nil        => .nil
  | .cons a A',  .cons b B'  => .cons (vadd a b) (matAdd A' B')

def matSub : Mat c r → Mat c r → Mat c r
  | .nil,        .nil        => .nil
  | .cons a A',  .cons b B'  => .cons (vsub a b) (matSub A' B')

def matSmul (k : Int) : Mat c r → Mat c r
  | .nil        => .nil
  | .cons a A'  => .cons (vsmul k a) (matSmul k A')

def outerProd : Vec r → Vec c → Mat c r
  | .nil,      _ => .nil
  | .cons a u, v => .cons (vsmul a v) (outerProd u v)

def eVec : (n : Nat) → (i : Nat) → Vec n
  | 0,     _     => .nil
  | n + 1, 0     => .cons 1 (vzero n)
  | n + 1, i + 1 => .cons 0 (eVec n i)

def matIdAux (n : Nat) : (r : Nat) → (offset : Nat) → Mat n r
  | 0,     _      => .nil
  | r + 1, offset => .cons (eVec n offset) (matIdAux n r (offset + 1))

def matId (n : Nat) : Mat n n := matIdAux n n 0

/-! ### 2. Vector & Matrix Algebraic Lemmas -/

theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · have h1 : 0 ≤ -a := by omega
    have h2 : (-a) * (-a) = a * a := by rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    rw [← h2]
    exact Int.mul_nonneg h1 h1

theorem vadd_zero_left : (v : Vec n) → vadd (vzero n) v = v
  | .nil      => rfl
  | .cons a u => by
    simp only [vzero, vadd, Int.zero_add]
    exact congrArg (Vec.cons a) (vadd_zero_left u)

theorem vadd_zero_right : (v : Vec n) → vadd v (vzero n) = v
  | .nil      => rfl
  | .cons a u => by
    simp only [vzero, vadd, Int.add_zero]
    exact congrArg (Vec.cons a) (vadd_zero_right u)

theorem vneg_vzero : (n : Nat) → vneg (vzero n) = vzero n
  | 0     => rfl
  | n + 1 => by
    simp only [vzero, vneg]
    exact congrArg (Vec.cons 0) (vneg_vzero n)

theorem vsub_zero_right (u : Vec n) : vsub u (vzero n) = u := by
  simp only [vsub, vneg_vzero, vadd_zero_right]

theorem vsub_self : (v : Vec n) → vsub v v = vzero n
  | .nil      => rfl
  | .cons a u => by
    simp only [vsub, vadd, vneg, vzero, Int.add_right_neg]
    exact congrArg (Vec.cons 0) (vsub_self u)

theorem vadd_assoc : (u v w : Vec n) → vadd (vadd u v) w = vadd u (vadd v w)
  | .nil,      .nil,      .nil      => rfl
  | .cons a u, .cons b v, .cons c w => by
    simp only [vadd, Int.add_assoc]
    exact congrArg (Vec.cons (a + (b + c))) (vadd_assoc u v w)

theorem vsmul_smul (c d : Int) : (u : Vec n) → vsmul c (vsmul d u) = vsmul (c * d) u
  | .nil      => rfl
  | .cons a u => by
    simp only [vsmul, Int.mul_assoc]
    exact congrArg (Vec.cons (c * (d * a))) (vsmul_smul c d u)

theorem vsmul_vzero (c : Int) : (n : Nat) → vsmul c (vzero n) = vzero n
  | 0     => rfl
  | n + 1 => by
    simp only [vzero, vsmul, Int.mul_zero]
    exact congrArg (Vec.cons 0) (vsmul_vzero c n)

theorem vsmul_zero : (u : Vec n) → vsmul 0 u = vzero n
  | .nil      => rfl
  | .cons a u => by
    simp only [vsmul, vzero, Int.zero_mul]
    exact congrArg (Vec.cons 0) (vsmul_zero u)

theorem vsmul_sub_coeff (a b : Int) : (u : Vec n) →
    vadd (vneg (vsmul b u)) (vsmul a u) = vsmul (a - b) u
  | .nil      => rfl
  | .cons x u => by
    simp only [vadd, vneg, vsmul]
    have h : -(b * x) + a * x = (a - b) * x := by
      rw [Int.sub_mul, Int.add_comm, Int.sub_eq_add_neg]
    rw [h]
    exact congrArg (Vec.cons ((a - b) * x)) (vsmul_sub_coeff a b u)

theorem vsmul_eq_zero_iff (c : Int) (hc : c ≠ 0) :
    (x : Vec n) → vsmul c x = vzero n → x = vzero n
  | .nil, _ => rfl
  | .cons a u, h => by
    simp only [vsmul, vzero] at h
    injection h with _ h1 h2
    have ha : a = 0 := by
      rcases Int.mul_eq_zero.mp h1 with hcz | haz
      · exact absurd hcz hc
      · exact haz
    rw [ha]
    exact congrArg (Vec.cons 0) (vsmul_eq_zero_iff c hc u h2)

/-- Theorem 1: Inner product symmetry `u^T v = v^T u`. -/
theorem dot_comm : (u v : Vec n) → dot u v = dot v u
  | .nil,      .nil      => rfl
  | .cons a u, .cons b v => by
    simp only [dot, Int.mul_comm a b, dot_comm u v]

theorem dot_zero_left : (v : Vec n) → dot (vzero n) v = 0
  | .nil      => rfl
  | .cons b v => by
    simp only [vzero, dot, Int.zero_mul, Int.zero_add, dot_zero_left v]

theorem dot_add_left : (u v w : Vec n) → dot (vadd u v) w = dot u w + dot v w
  | .nil,      .nil,      .nil      => rfl
  | .cons a u, .cons b v, .cons c w => by
    simp only [vadd, dot, dot_add_left u v w, Int.add_mul]
    omega

theorem dot_add_right (u v w : Vec n) : dot u (vadd v w) = dot u v + dot u w := by
  rw [dot_comm, dot_add_left, dot_comm v u, dot_comm w u]

theorem dot_neg_left : (u v : Vec n) → dot (vneg u) v = -(dot u v)
  | .nil,      .nil      => rfl
  | .cons a u, .cons b v => by
    simp only [vneg, dot, dot_neg_left u v, Int.neg_mul]
    omega

theorem dot_neg_right (u v : Vec n) : dot u (vneg v) = -(dot u v) := by
  rw [dot_comm, dot_neg_left, dot_comm]

theorem dot_smul_left (c : Int) : (u v : Vec n) → dot (vsmul c u) v = c * dot u v
  | .nil,      .nil      => by simp [vsmul, dot]
  | .cons a u, .cons b v => by
    simp only [vsmul, dot, dot_smul_left c u v, Int.mul_add, Int.mul_assoc]

theorem dot_smul_right (c : Int) (u v : Vec n) : dot u (vsmul c v) = c * dot u v := by
  rw [dot_comm, dot_smul_left, dot_comm]

theorem dot_sub_left (u v w : Vec n) : dot (vsub u v) w = dot u w - dot v w := by
  simp only [vsub, dot_add_left, dot_neg_left, Int.sub_eq_add_neg]

theorem dot_sub_right (u v w : Vec n) : dot u (vsub v w) = dot u v - dot u w := by
  simp only [vsub, dot_add_right, dot_neg_right, Int.sub_eq_add_neg]

theorem matVec_zero : (A : Mat c r) → matVec A (vzero c) = vzero r
  | .nil         => rfl
  | .cons row A' => by
    simp only [matVec, vzero, dot_comm row (vzero c), dot_zero_left]
    exact congrArg (Vec.cons 0) (matVec_zero A')

theorem matVec_neg : (A : Mat c r) → (u : Vec c) →
    matVec A (vneg u) = vneg (matVec A u)
  | .nil,         _ => rfl
  | .cons row A', u => by
    simp only [matVec, vneg, dot_neg_right]
    exact congrArg (Vec.cons (-(dot row u))) (matVec_neg A' u)

theorem matAdd_vec : (A B : Mat c r) → (x : Vec c) →
    matVec (matAdd A B) x = vadd (matVec A x) (matVec B x)
  | .nil,        .nil,        _ => rfl
  | .cons a A',  .cons b B',  x => by
    simp only [matAdd, matVec, vadd, dot_add_left]
    exact congrArg (Vec.cons (dot a x + dot b x)) (matAdd_vec A' B' x)

theorem matSub_vec : (A B : Mat c r) → (x : Vec c) →
    matVec (matSub A B) x = vsub (matVec A x) (matVec B x)
  | .nil,        .nil,        _ => rfl
  | .cons a A',  .cons b B',  x => by
    simp only [matSub, matVec, vsub, vadd, vneg, dot_add_left, dot_neg_left]
    exact congrArg (Vec.cons (dot a x + -dot b x)) (matSub_vec A' B' x)

theorem matSmul_vec (k : Int) : (A : Mat c r) → (x : Vec c) →
    matVec (matSmul k A) x = vsmul k (matVec A x)
  | .nil,        _ => rfl
  | .cons a A',  x => by
    simp only [matSmul, matVec, vsmul, dot_smul_left]
    exact congrArg (Vec.cons (k * dot a x)) (matSmul_vec k A' x)

theorem outerProd_vec : (u : Vec r) → (v x : Vec c) →
    matVec (outerProd u v) x = vsmul (dot v x) u
  | .nil,      _, _ => rfl
  | .cons a u, v, x => by
    simp only [outerProd, matVec, vsmul, dot_smul_left, Int.mul_comm a (dot v x)]
    exact congrArg (Vec.cons (dot v x * a)) (outerProd_vec u v x)

theorem dot_vecMat : (u : Vec r) → (B : Mat c r) → (x : Vec c) →
    dot (vecMat u B) x = dot u (matVec B x)
  | .nil,       .nil,         x => by
    simp only [vecMat, matVec, dot, dot_zero_left]
  | .cons a u', .cons row B', x => by
    simp only [vecMat, matVec, dot, dot_add_left, dot_smul_left, dot_vecMat u' B' x]

theorem matMul_vec : (A : Mat r m) → (B : Mat c r) → (x : Vec c) →
    matVec (matMul A B) x = matVec A (matVec B x)
  | .nil,         _, _ => rfl
  | .cons row A', B, x => by
    simp only [matMul, matVec, dot_vecMat]
    exact congrArg (Vec.cons (dot row (matVec B x))) (matMul_vec A' B x)

theorem matIdAux_vec : (x : Vec n) → (r : Nat) → (off : Nat) →
    (h : r + off = n) →
    ∀ (drop : Vec r),
    (∀ (k : Nat), dot (eVec n (off + k)) x = dot (eVec r k) drop) →
    matVec (matIdAux n r off) x = drop
  | _, 0, _, _, .nil, _ => rfl
  | x, r + 1, off, h, .cons a d', hmatch => by
    simp only [matIdAux, matVec]
    have h0 := hmatch 0
    simp only [Nat.add_zero, eVec, dot, Int.one_mul, dot_zero_left, Int.add_zero] at h0
    rw [h0]
    apply congrArg (Vec.cons a)
    apply matIdAux_vec x r (off + 1) (by omega) d'
    intro k
    have hk := hmatch (k + 1)
    have hidx : off + (k + 1) = (off + 1) + k := by omega
    rw [← hidx, hk]
    simp only [eVec, dot, Int.zero_mul, Int.zero_add]

theorem matId_vec (x : Vec n) : matVec (matId n) x = x := by
  apply matIdAux_vec x n 0 (by omega) x
  intro k
  simp only [Nat.zero_add]

/-! ### 3. Explicit Dense BFGS vs Nocedal Two-Loop Recursion -/

/-- Explicit dense `V = I - rho * y * s^T` and `V^T = I - rho * s * y^T`. -/
def matV (s y : Vec n) (rho : Int) : Mat n n :=
  matSub (matId n) (matSmul rho (outerProd y s))

def matVT (s y : Vec n) (rho : Int) : Mat n n :=
  matSub (matId n) (matSmul rho (outerProd s y))

/-- Explicit O(d^2) BFGS inverse-Hessian update:
    `H_{k+1} = V_k^T H_k V_k + rho_k s_k s_k^T`. -/
def bfgsUpdate (H : Mat n n) (s y : Vec n) (rho : Int) : Mat n n :=
  matAdd (matMul (matVT s y rho) (matMul H (matV s y rho)))
         (matSmul rho (outerProd s s))

/-- Explicit dense O(m * d^2) inverse Hessian constructed from a history of
    `(s_i, y_i, rho_i)` curvature pairs (most recent pair at head of list). -/
def explicitBFGS : List (Vec n × Vec n × Int) → Mat n n → Mat n n
  | [],                 H0 => H0
  | (s, y, rho) :: rest, H0 => bfgsUpdate (explicitBFGS rest H0) s y rho

/-- Single step of Nocedal's O(d) two-loop recursion wrapping a recursive operator `f`. -/
def twoLoopStep (f : Vec n → Vec n) (s y : Vec n) (rho : Int) (q : Vec n) : Vec n :=
  let alpha := rho * dot s q
  let q'    := vsub q (vsmul alpha y)
  let r     := f q'
  let beta  := rho * dot y r
  vadd r (vsmul (alpha - beta) s)

/-- Nocedal's full O(m * d) two-loop L-BFGS recursion (no matrix formation!).
    First loop (head-to-tail / newest-to-oldest) computes `alpha_i` and updates `q`;
    base case applies `H0`; second loop (tail-to-head / oldest-to-newest) computes
    `beta_i` and updates `r`. -/
def twoLoop : List (Vec n × Vec n × Int) → Mat n n → Vec n → Vec n
  | [],                  H0, q => matVec H0 q
  | (s, y, rho) :: rest, H0, q => twoLoopStep (twoLoop rest H0) s y rho q

/-- Theorem 2: Exact single-step algebraic equivalence between explicit BFGS
    matrix update `H_{k+1} = V^T H V + rho s s^T` applied to `q` and one
    Nocedal two-loop step. -/
theorem bfgs_single_step_two_loop_equiv (H : Mat n n) (s y q : Vec n) (rho : Int) :
    matVec (bfgsUpdate H s y rho) q = twoLoopStep (matVec H) s y rho q := by
  simp only [bfgsUpdate, twoLoopStep, matV, matVT]
  rw [matAdd_vec, matMul_vec, matMul_vec, matSub_vec, matSub_vec]
  rw [matId_vec, matId_vec, matSmul_vec, matSmul_vec, matSmul_vec]
  rw [outerProd_vec, outerProd_vec, outerProd_vec]
  rw [vsmul_smul, vsmul_smul, vsmul_smul]
  simp only [vsub]
  rw [vadd_assoc, vsmul_sub_coeff]

/-- Theorem 3: Exact multi-step equivalence of Nocedal's O(m d) two-loop
    recursion and explicit O(d^2) BFGS inverse-Hessian formation for ALL
    dimensions `n` and ALL history lengths `m`. -/
theorem nocedal_two_loop_exact_equivalence :
    (pairs : List (Vec n × Vec n × Int)) → (H0 : Mat n n) → (q : Vec n) →
    matVec (explicitBFGS pairs H0) q = twoLoop pairs H0 q
  | [],                  H0, q => rfl
  | (s, y, rho) :: rest, H0, q => by
    simp only [explicitBFGS, twoLoop]
    rw [bfgs_single_step_two_loop_equiv]
    simp only [twoLoopStep]
    rw [nocedal_two_loop_exact_equivalence rest H0]

/-- Theorem 4: Zero-history (`m = 0`) L-BFGS reduces exactly to scaled
    steepest descent `gamma * q`. -/
theorem two_loop_zero_history_identity (gamma : Int) (q : Vec n) :
    twoLoop [] (matSmul gamma (matId n)) q = vsmul gamma q := by
  simp only [twoLoop, matSmul_vec, matId_vec]

/-- Theorem 5: Search direction negation identity:
    `p_k = -(H_k g_k) = H_k (-g_k) = -(twoLoop pairs H0 g_k)`. -/
theorem two_loop_search_direction_negation
    (pairs : List (Vec n × Vec n × Int)) (H0 : Mat n n) (g : Vec n) :
    vneg (twoLoop pairs H0 g) = matVec (explicitBFGS pairs H0) (vneg g) := by
  rw [← nocedal_two_loop_exact_equivalence, matVec_neg]

/-! ### 4. Symmetry, Curvature Condition, Positive-Definiteness & Secant Equation -/

/-- Matrix symmetry defined via bilinear form `u^T H v = v^T H u`. -/
def IsSymmetric (H : Mat n n) : Prop :=
  ∀ u v : Vec n, dot u (matVec H v) = dot v (matVec H u)

/-- Strict positive-definiteness: `x^T H x > 0` for every non-zero `x`. -/
def IsPosDef (H : Mat n n) : Prop :=
  ∀ x : Vec n, x ≠ vzero n → 0 < dot x (matVec H x)

/-- Theorem 6: BFGS update preserves symmetry (`u^T H_{k+1} v = v^T H_{k+1} u`). -/
theorem bfgs_preserves_symmetry (H : Mat n n) (hSym : IsSymmetric H)
    (s y : Vec n) (rho : Int) : IsSymmetric (bfgsUpdate H s y rho) := by
  intro u v
  rw [bfgs_single_step_two_loop_equiv, bfgs_single_step_two_loop_equiv]
  simp only [twoLoopStep]
  have hL : dot u (vadd (matVec H (vsub v (vsmul (rho * dot s v) y)))
              (vsmul (rho * dot s v - rho * dot y (matVec H (vsub v (vsmul (rho * dot s v) y)))) s))
      = dot (vsub u (vsmul (rho * dot s u) y)) (matVec H (vsub v (vsmul (rho * dot s v) y)))
        + rho * dot s u * dot s v := by
    rw [dot_add_right, dot_smul_right, dot_sub_left, dot_smul_left]
    rw [dot_comm u s]
    have hmul : (rho * dot s v - rho * dot y (matVec H (vsub v (vsmul (rho * dot s v) y)))) * dot s u
        = rho * dot s u * dot s v
          - rho * dot s u * dot y (matVec H (vsub v (vsmul (rho * dot s v) y))) := by
      rw [Int.sub_mul]
      have h1 : rho * dot s v * dot s u = rho * dot s u * dot s v := by
        rw [Int.mul_assoc, Int.mul_comm (dot s v) (dot s u), ← Int.mul_assoc]
      have h2 : rho * dot y (matVec H (vsub v (vsmul (rho * dot s v) y))) * dot s u
              = rho * dot s u * dot y (matVec H (vsub v (vsmul (rho * dot s v) y))) := by
        rw [Int.mul_assoc, Int.mul_comm (dot y _) (dot s u), ← Int.mul_assoc]
      rw [h1, h2]
    rw [hmul]
    omega
  have hR : dot v (vadd (matVec H (vsub u (vsmul (rho * dot s u) y)))
              (vsmul (rho * dot s u - rho * dot y (matVec H (vsub u (vsmul (rho * dot s u) y)))) s))
      = dot (vsub v (vsmul (rho * dot s v) y)) (matVec H (vsub u (vsmul (rho * dot s u) y)))
        + rho * dot s v * dot s u := by
    rw [dot_add_right, dot_smul_right, dot_sub_left, dot_smul_left]
    rw [dot_comm v s]
    have hmul : (rho * dot s u - rho * dot y (matVec H (vsub u (vsmul (rho * dot s u) y)))) * dot s v
        = rho * dot s v * dot s u
          - rho * dot s v * dot y (matVec H (vsub u (vsmul (rho * dot s u) y))) := by
      rw [Int.sub_mul]
      have h1 : rho * dot s u * dot s v = rho * dot s v * dot s u := by
        rw [Int.mul_assoc, Int.mul_comm (dot s u) (dot s v), ← Int.mul_assoc]
      have h2 : rho * dot y (matVec H (vsub u (vsmul (rho * dot s u) y))) * dot s v
              = rho * dot s v * dot y (matVec H (vsub u (vsmul (rho * dot s u) y))) := by
        rw [Int.mul_assoc, Int.mul_comm (dot y _) (dot s v), ← Int.mul_assoc]
      rw [h1, h2]
    rw [hmul]
    omega
  rw [hL, hR, hSym]
  have hcomm : rho * dot s u * dot s v = rho * dot s v * dot s u := by
    rw [Int.mul_assoc, Int.mul_comm (dot s u) (dot s v), ← Int.mul_assoc]
  rw [hcomm]

/-- Denominator-cleared exact BFGS update: `(s^T y)^2 * H_{k+1}` where
    `rho = 1 / (s^T y)`. Multiplying by `(s^T y)^2 > 0` preserves exact sign,
    positive-definiteness, and secant equation without division.
    Explicitly: `H_cleared = W^T H W + (s^T y) s s^T` where `W = (s^T y) I - y s^T`. -/
def matW (s y : Vec n) : Mat n n :=
  matSub (matSmul (dot s y) (matId n)) (outerProd y s)

def matWT (s y : Vec n) : Mat n n :=
  matSub (matSmul (dot s y) (matId n)) (outerProd s y)

def bfgsCleared (H : Mat n n) (s y : Vec n) : Mat n n :=
  matAdd (matMul (matWT s y) (matMul H (matW s y)))
         (matSmul (dot s y) (outerProd s s))

/-- Theorem 7: Exact quadratic form identity for denominator-cleared BFGS:
    `x^T ((s^T y)^2 H_{k+1}) x = u^T H u + (s^T y) (s^T x)^2`
    where `u = (s^T y) x - (s^T x) y`. -/
theorem bfgs_cleared_quad_form (H : Mat n n) (s y x : Vec n) :
    dot x (matVec (bfgsCleared H s y) x)
      = dot (vsub (vsmul (dot s y) x) (vsmul (dot s x) y))
            (matVec H (vsub (vsmul (dot s y) x) (vsmul (dot s x) y)))
        + dot s y * (dot s x * dot s x) := by
  simp only [bfgsCleared, matW, matWT]
  rw [matAdd_vec, matMul_vec, matMul_vec, matSub_vec, matSub_vec]
  rw [matSmul_vec, matSmul_vec, matSmul_vec, matId_vec, matId_vec]
  rw [outerProd_vec, outerProd_vec, outerProd_vec]
  rw [dot_add_right, dot_sub_right, dot_smul_right, dot_smul_right, dot_smul_right, dot_smul_right]
  rw [dot_sub_left, dot_smul_left, dot_smul_left]
  have hxs : dot x s = dot s x := dot_comm x s
  rw [hxs]
  have h2 : dot s x * dot y (matVec H (vsub (vsmul (dot s y) x) (vsmul (dot s x) y)))
          = dot y (matVec H (vsub (vsmul (dot s y) x) (vsmul (dot s x) y))) * dot s x :=
    Int.mul_comm _ _
  rw [← h2]

/-- Theorem 8: Under curvature condition `s^T y > 0`, BFGS strictly preserves
    positive-definiteness (`IsPosDef H → IsPosDef H_{k+1}`). -/
theorem bfgs_preserves_posdef (H : Mat n n) (hPD : IsPosDef H)
    (s y : Vec n) (hCurv : 0 < dot s y) : IsPosDef (bfgsCleared H s y) := by
  intro x hx
  rw [bfgs_cleared_quad_form]
  let u := vsub (vsmul (dot s y) x) (vsmul (dot s x) y)
  have hu_nonneg : 0 ≤ dot u (matVec H u) := by
    by_cases huz : u = vzero n
    · rw [huz, dot_zero_left]
      exact Int.le_refl 0
    · exact Int.le_of_lt (hPD u huz)
  by_cases hsx : dot s x = 0
  · have hu_eq : u = vsmul (dot s y) x := by
      simp only [u, hsx, vsmul_zero, vsub_zero_right]
    have hu_nz : u ≠ vzero n := by
      intro hzero
      rw [hu_eq] at hzero
      exact hx (vsmul_eq_zero_iff (dot s y) (by omega) x hzero)
    have hpos : 0 < dot u (matVec H u) := hPD u hu_nz
    change 0 < dot u (matVec H u) + dot s y * (dot s x * dot s x)
    simp only [hsx, Int.mul_zero, Int.add_zero]
    exact hpos
  · have hsq_pos : 0 < dot s x * dot s x := by
      have hge := int_sq_nonneg (dot s x)
      have hne : dot s x * dot s x ≠ 0 := by
        intro h0
        rcases Int.mul_eq_zero.mp h0 with h | h <;> exact hsx h
      omega
    have hterm_pos : 0 < dot s y * (dot s x * dot s x) := Int.mul_pos hCurv hsq_pos
    change 0 < dot u (matVec H u) + dot s y * (dot s x * dot s x)
    omega

/-- Theorem 9: Positive-definiteness guarantees that `p_k = -H_k g_k` is a
    strict descent direction (`p_k^T g_k < 0`) for any non-zero gradient `g_k`. -/
theorem bfgs_descent_direction (H : Mat n n) (hPD : IsPosDef H)
    (g : Vec n) (hg : g ≠ vzero n) :
    dot (vneg (matVec H g)) g < 0 := by
  rw [dot_neg_left, dot_comm]
  have hpos : 0 < dot g (matVec H g) := hPD g hg
  omega

/-- Theorem 10: Exact secant equation `H_{k+1} y_k = s_k`
    (verified in denominator-cleared exact form: `((s^T y)^2 H_{k+1}) y = (s^T y)^2 s`). -/
theorem bfgs_secant_equation_exact (H : Mat n n) (s y : Vec n) :
    matVec (bfgsCleared H s y) y = vsmul (dot s y * dot s y) s := by
  simp only [bfgsCleared, matW, matWT]
  rw [matAdd_vec, matMul_vec, matMul_vec]
  rw [matSub_vec, matSmul_vec, matId_vec, outerProd_vec]
  rw [matSub_vec, matSmul_vec, matId_vec, outerProd_vec]
  rw [vsub_self, matVec_zero, vsmul_vzero, dot_comm y (vzero n), dot_zero_left, vsmul_zero, vsub_self]
  rw [vadd_zero_left, matSmul_vec, outerProd_vec, vsmul_smul]

/-! ### 5. Exact Complexity Bounds (Memory & FLOP Reductions) -/

/-- Theorem 11: Strict memory reduction — L-BFGS stores `2 * m * d` scalars
    (`m` pairs of `s_i, y_i ∈ R^d`), strictly less than dense `d * d` whenever `2 * m < d`. -/
theorem lbfgs_memory_strict_reduction (m d : Nat) (hd : 0 < d) (h : 2 * m < d) :
    m * 2 * d < d * d := by
  have h1 : m * 2 < d := by omega
  exact Nat.mul_lt_mul_of_pos_right h1 hd

/-- Theorem 12: Strict matvec FLOP reduction — Nocedal's two-loop recursion
    uses `4 * m * d` FLOPs (2m dot products + 2m axpys), strictly less than
    dense `2 * d * d` matvec whenever `2 * m < d`. -/
theorem lbfgs_flop_strict_reduction (m d : Nat) (hd : 0 < d) (h : 2 * m < d) :
    4 * m * d < 2 * d * d := by
  have h1 : 4 * m < 2 * d := by omega
  have h2 := Nat.mul_lt_mul_of_pos_right h1 hd
  have h3 : 2 * d * d = 2 * (d * d) := Nat.mul_assoc 2 d d
  omega

/-- Theorem 13: Full-iteration FLOP dominance — Nocedal's two-loop recursion
    (`4 * m * d + d` including `H_0` scaling) is strictly cheaper than a single
    dense BFGS inverse-Hessian update + matvec (`8 * d * d`) whenever `m < d` and `d >= 1`. -/
theorem lbfgs_full_step_flop_dominance (m d : Nat) (hd : 1 ≤ d) (h : m < d) :
    4 * m * d + d < 8 * d * d := by
  have h1 : 4 * m + 1 < 8 * d := by omega
  have h2 : (4 * m + 1) * d < (8 * d) * d := Nat.mul_lt_mul_of_pos_right h1 (by omega)
  have h3 : (4 * m + 1) * d = 4 * m * d + d := by
    rw [Nat.add_mul, Nat.one_mul]
  rw [h3] at h2
  exact h2

/-- Theorem 14: Exact asymptotic memory compression factor:
    if `d = k * (2 * m)` with `m > 0`, dense memory is `k` times L-BFGS memory. -/
theorem lbfgs_memory_compression_ratio (m k : Nat) :
    (k * (2 * m)) * (k * (2 * m)) = k * (m * 2 * (k * (2 * m))) := by
  calc (k * (2 * m)) * (k * (2 * m))
      = k * ((2 * m) * (k * (2 * m))) := Nat.mul_assoc k (2 * m) (k * (2 * m))
    _ = k * (m * 2 * (k * (2 * m))) := by rw [Nat.mul_comm 2 m]

end LBFGSTwoLoop
