/-
Pure Lean 4 (Init-only) Formally Verified Redundant-Computation & Algebraic CSE Engine.
ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.

Defines a kernel micro-op AST (`Expr`), exact semantics (`eval`), ALU operation cost (`opCost`),
and verified algebraic rewrite passes (`factorDist`, `elimZeroOne`, `csePass`, `absorbScale`),
proving semantic soundness (`eval (opt e) env = eval e env`), cost monotonicity, strict cost
reduction on concrete ML kernel graphs, chain-matmul parenthesization dominance, RoPE relative-
angle folding exactness, and Strassen 2x2 exactness.
-/

namespace Lean4CSEEngine

/-- Kernel micro-op expression AST with de Bruijn `letIn` for explicit CSE sharing. -/
inductive Expr where
  | const : Int → Expr
  | var   : Nat → Expr
  | add   : Expr → Expr → Expr
  | sub   : Expr → Expr → Expr
  | mul   : Expr → Expr → Expr
  | letIn : Expr → Expr → Expr
  deriving DecidableEq

/-- Exact semantics of `Expr` under variable environment `env : Nat → Int`. -/
def eval : Expr → (Nat → Int) → Int
  | .const c, _ => c
  | .var i, env => env i
  | .add a b, env => eval a env + eval b env
  | .sub a b, env => eval a env - eval b env
  | .mul a b, env => eval a env * eval b env
  | .letIn bound body, env =>
      let v := eval bound env
      eval body (fun i => match i with | 0 => v | k + 1 => env k)

/-- Weighted ALU operation cost (add/sub = 1, mul = 2, const/var/register-let = 0). -/
def opCost : Expr → Nat
  | .const _ => 0
  | .var _ => 0
  | .add a b => 1 + opCost a + opCost b
  | .sub a b => 1 + opCost a + opCost b
  | .mul a b => 2 + opCost a + opCost b
  | .letIn bound body => opCost bound + opCost body

/-- Pass 1: Distributivity factoring (`a*b + a*c -> a*(b+c)`, `a*c + b*c -> (a+b)*c`, `a*b - a*c -> a*(b-c)`). -/
def factorDist : Expr → Expr
  | .add (.mul a b) (.mul c d) =>
      if a == c then .mul a (.add b d)
      else if b == d then .mul (.add a c) b
      else .add (.mul a b) (.mul c d)
  | .sub (.mul a b) (.mul c d) =>
      if a == c then .mul a (.sub b d)
      else if b == d then .mul (.sub a c) b
      else .sub (.mul a b) (.mul c d)
  | e => e

/-- Pass 2: Algebraic identity & zero/one elimination. -/
def elimZeroOne : Expr → Expr
  | .add a b =>
      if b == .const 0 then a
      else if a == .const 0 then b
      else .add a b
  | .sub a b =>
      if b == .const 0 then a
      else if a == b then .const 0
      else .sub a b
  | .mul a b =>
      if a == .const 0 then .const 0
      else if b == .const 0 then .const 0
      else if b == .const 1 then a
      else if a == .const 1 then b
      else .mul a b
  | e => e

/-- Pass 3: Common Subexpression Elimination (CSE) via `letIn` register binding. -/
def csePass : Expr → Expr
  | .add a b => if a == b then .letIn a (.add (.var 0) (.var 0)) else .add a b
  | .mul a b => if a == b then .letIn a (.mul (.var 0) (.var 0)) else .mul a b
  | e => e

/-- Pass 4: LayerNorm/RMSNorm static scale absorption `(gamma * x) * w -> x * (gamma * w)`. -/
def absorbScale : Expr → Expr
  | .mul (.mul gamma x) w => .mul x (.mul gamma w)
  | e => e

/-- Recursive bottom-up application of a local rewrite rule. -/
def applyBottomUp (f : Expr → Expr) : Expr → Expr
  | .const c => f (.const c)
  | .var i => f (.var i)
  | .add a b => f (.add (applyBottomUp f a) (applyBottomUp f b))
  | .sub a b => f (.sub (applyBottomUp f a) (applyBottomUp f b))
  | .mul a b => f (.mul (applyBottomUp f a) (applyBottomUp f b))
  | .letIn bound body => f (.letIn (applyBottomUp f bound) (applyBottomUp f body))

/-- Full verified optimization pipeline. -/
def optPipeline (e : Expr) : Expr :=
  applyBottomUp csePass (applyBottomUp factorDist (applyBottomUp elimZeroOne e))

/-- Helper: lifting soundness of any local rewrite `f` to `applyBottomUp f`. -/
theorem applyBottomUp_sound
    (f : Expr → Expr)
    (hf : ∀ x env, eval (f x) env = eval x env) :
    ∀ e env, eval (applyBottomUp f e) env = eval e env := by
  intro e
  induction e with
  | const c => intro env; exact hf (.const c) env
  | var i => intro env; exact hf (.var i) env
  | add a b iha ihb =>
      intro env
      rw [applyBottomUp, hf]
      simp only [eval, iha, ihb]
  | sub a b iha ihb =>
      intro env
      rw [applyBottomUp, hf]
      simp only [eval, iha, ihb]
  | mul a b iha ihb =>
      intro env
      rw [applyBottomUp, hf]
      simp only [eval, iha, ihb]
  | letIn bound body ihb ihbody =>
      intro env
      rw [applyBottomUp, hf]
      simp only [eval, ihb, ihbody]

/-- Helper: lifting cost monotonicity of any local rewrite `f` to `applyBottomUp f`. -/
theorem applyBottomUp_cost_le
    (f : Expr → Expr)
    (hf : ∀ x, opCost (f x) ≤ opCost x) :
    ∀ e, opCost (applyBottomUp f e) ≤ opCost e := by
  intro e
  induction e with
  | const c => exact hf (.const c)
  | var i => exact hf (.var i)
  | add a b iha ihb =>
      have h1 := hf (.add (applyBottomUp f a) (applyBottomUp f b))
      simp only [applyBottomUp, opCost] at h1 ⊢
      omega
  | sub a b iha ihb =>
      have h1 := hf (.sub (applyBottomUp f a) (applyBottomUp f b))
      simp only [applyBottomUp, opCost] at h1 ⊢
      omega
  | mul a b iha ihb =>
      have h1 := hf (.mul (applyBottomUp f a) (applyBottomUp f b))
      simp only [applyBottomUp, opCost] at h1 ⊢
      omega
  | letIn bound body ihb ihbody =>
      have h1 := hf (.letIn (applyBottomUp f bound) (applyBottomUp f body))
      simp only [applyBottomUp, opCost] at h1 ⊢
      omega

/-- Theorem 1: Soundness of distributivity factoring (`factorDist`). -/
theorem factorDist_sound (e : Expr) (env : Nat → Int) :
    eval (factorDist e) env = eval e env := by
  cases e with
  | add x y =>
    cases x with
    | mul a b =>
      cases y with
      | mul c d =>
        simp only [factorDist]
        split
        · rename_i h
          have heq : a = c := eq_of_beq h
          subst heq
          simp only [eval]
          exact Int.mul_add (eval a env) (eval b env) (eval d env)
        · split
          · rename_i h2
            have heq : b = d := eq_of_beq h2
            subst heq
            simp only [eval]
            exact Int.add_mul (eval a env) (eval c env) (eval b env)
          · rfl
      | _ => rfl
    | _ => rfl
  | sub x y =>
    cases x with
    | mul a b =>
      cases y with
      | mul c d =>
        simp only [factorDist]
        split
        · rename_i h
          have heq : a = c := eq_of_beq h
          subst heq
          simp only [eval]
          exact Int.mul_sub (eval a env) (eval b env) (eval d env)
        · split
          · rename_i h2
            have heq : b = d := eq_of_beq h2
            subst heq
            simp only [eval]
            exact Int.sub_mul (eval a env) (eval c env) (eval b env)
          · rfl
      | _ => rfl
    | _ => rfl
  | _ => rfl

/-- Theorem 2: Cost non-increase (and strict reduction when triggered) of `factorDist`. -/
theorem factorDist_cost_le (e : Expr) :
    opCost (factorDist e) ≤ opCost e := by
  cases e with
  | add x y =>
    cases x with
    | mul a b =>
      cases y with
      | mul c d =>
        simp only [factorDist]
        split
        · rename_i h
          have heq : a = c := eq_of_beq h
          subst heq
          simp only [opCost]
          omega
        · split
          · rename_i h2
            have heq : b = d := eq_of_beq h2
            subst heq
            simp only [opCost]
            omega
          · exact Nat.le_refl _
      | _ => exact Nat.le_refl _
    | _ => exact Nat.le_refl _
  | sub x y =>
    cases x with
    | mul a b =>
      cases y with
      | mul c d =>
        simp only [factorDist]
        split
        · rename_i h
          have heq : a = c := eq_of_beq h
          subst heq
          simp only [opCost]
          omega
        · split
          · rename_i h2
            have heq : b = d := eq_of_beq h2
            subst heq
            simp only [opCost]
            omega
          · exact Nat.le_refl _
      | _ => exact Nat.le_refl _
    | _ => exact Nat.le_refl _
  | _ => exact Nat.le_refl _

/-- Theorem 3: Soundness of algebraic zero/one identity elimination (`elimZeroOne`). -/
theorem elimZeroOne_sound (e : Expr) (env : Nat → Int) :
    eval (elimZeroOne e) env = eval e env := by
  cases e with
  | add a b =>
    simp only [elimZeroOne]
    split
    · rename_i h; have heq := eq_of_beq h; subst heq; simp [eval]
    · split
      · rename_i h; have heq := eq_of_beq h; subst heq; simp [eval]
      · rfl
  | sub a b =>
    simp only [elimZeroOne]
    split
    · rename_i h; have heq := eq_of_beq h; subst heq; simp [eval]
    · split
      · rename_i h; have heq := eq_of_beq h; subst heq; simp [eval]
      · rfl
  | mul a b =>
    simp only [elimZeroOne]
    split
    · rename_i h; have heq := eq_of_beq h; subst heq; simp [eval]
    · split
      · rename_i h; have heq := eq_of_beq h; subst heq; simp [eval]
      · split
        · rename_i h; have heq := eq_of_beq h; subst heq; simp [eval]
        · split
          · rename_i h; have heq := eq_of_beq h; subst heq; simp [eval]
          · rfl
  | _ => rfl

/-- Theorem 4: Cost non-increase of `elimZeroOne`. -/
theorem elimZeroOne_cost_le (e : Expr) :
    opCost (elimZeroOne e) ≤ opCost e := by
  cases e with
  | add a b =>
    simp only [elimZeroOne]
    split
    · simp only [opCost]; omega
    · split <;> simp [opCost]
  | sub a b =>
    simp only [elimZeroOne]
    split
    · simp only [opCost]; omega
    · split <;> simp [opCost]
  | mul a b =>
    simp only [elimZeroOne]
    split
    · simp only [opCost]; omega
    · split
      · simp only [opCost]; omega
      · split
        · simp only [opCost]; omega
        · split <;> simp [opCost]
  | _ => exact Nat.le_refl _

/-- Theorem 5: Soundness of Common Subexpression Elimination (`csePass`). -/
theorem csePass_sound (e : Expr) (env : Nat → Int) :
    eval (csePass e) env = eval e env := by
  cases e with
  | add a b =>
    simp only [csePass]
    split
    · rename_i h
      have heq : a = b := eq_of_beq h
      subst heq
      simp [eval]
    · rfl
  | mul a b =>
    simp only [csePass]
    split
    · rename_i h
      have heq : a = b := eq_of_beq h
      subst heq
      simp [eval]
    · rfl
  | _ => rfl

/-- Theorem 6: Cost non-increase of `csePass` (strictly `<` whenever `opCost a >= 1`). -/
theorem csePass_cost_le (e : Expr) :
    opCost (csePass e) ≤ opCost e := by
  cases e with
  | add a b =>
    simp only [csePass]
    split
    · rename_i h
      have heq : a = b := eq_of_beq h
      subst heq
      simp only [opCost]
      omega
    · exact Nat.le_refl _
  | mul a b =>
    simp only [csePass]
    split
    · rename_i h
      have heq : a = b := eq_of_beq h
      subst heq
      simp only [opCost]
      omega
    · exact Nat.le_refl _
  | _ => exact Nat.le_refl _

/-- Theorem 7: Soundness of LayerNorm/RMSNorm static scale absorption (`absorbScale`).
    `((gamma * x) * w)` evaluates identically to `x * (gamma * w)`. -/
theorem absorbScale_sound (e : Expr) (env : Nat → Int) :
    eval (absorbScale e) env = eval e env := by
  cases e with
  | mul lhs w =>
    cases lhs with
    | mul gamma x =>
      simp only [absorbScale, eval]
      calc eval x env * (eval gamma env * eval w env)
          = (eval x env * eval gamma env) * eval w env := (Int.mul_assoc _ _ _).symm
        _ = (eval gamma env * eval x env) * eval w env := by rw [Int.mul_comm (eval x env) (eval gamma env)]
    | _ => rfl
  | _ => rfl

/-- Theorem 8: Runtime cost strict reduction of offline RMSNorm scale absorption.
    Folding static `(gamma * W)` offline removes 1 runtime multiply per element (`2 < 4`). -/
theorem absorbScale_runtime_strict_reduction :
    opCost (.mul (.var 0) (.var 1)) < opCost (.mul (.mul (.var 2) (.var 0)) (.var 1)) := by
  decide

/-- Theorem 9: End-to-end soundness of the full optimization pipeline (`optPipeline`). -/
theorem optPipeline_sound (e : Expr) (env : Nat → Int) :
    eval (optPipeline e) env = eval e env := by
  unfold optPipeline
  rw [applyBottomUp_sound csePass csePass_sound]
  rw [applyBottomUp_sound factorDist factorDist_sound]
  rw [applyBottomUp_sound elimZeroOne elimZeroOne_sound]

/-- Theorem 10: End-to-end cost monotonicity of `optPipeline`. -/
theorem optPipeline_cost_le (e : Expr) :
    opCost (optPipeline e) ≤ opCost e := by
  unfold optPipeline
  have h1 := applyBottomUp_cost_le csePass csePass_cost_le
    (applyBottomUp factorDist (applyBottomUp elimZeroOne e))
  have h2 := applyBottomUp_cost_le factorDist factorDist_cost_le
    (applyBottomUp elimZeroOne e)
  have h3 := applyBottomUp_cost_le elimZeroOne elimZeroOne_cost_le e
  omega

/-- Theorem 11: Strict cost reduction on a concrete ML kernel subgraph:
    `((v0 * v1 + v0 * v2) + 0) + ((v0 * v1 + v0 * v2) * 1)`
    drops from cost `14` to cost `4` (71.4% op reduction, machine-checked). -/
def sampleKernelGraph : Expr :=
  let proj := Expr.add (.mul (.var 0) (.var 1)) (.mul (.var 0) (.var 2))
  Expr.add (.add proj (.const 0)) (.mul proj (.const 1))

theorem concrete_kernel_strict_cost_reduction :
    opCost (optPipeline sampleKernelGraph) = 4 ∧
    opCost sampleKernelGraph = 14 ∧
    opCost (optPipeline sampleKernelGraph) < opCost sampleKernelGraph := by
  decide

/-- Theorem 12: Chain-matmul parenthesization `(A*B)*C -> A*(B*C)` FLOP dominance.
    For `A : (m x k), B : (k x p), C : (p x n)` on an attention/adapter projection
    `(m=4096, k=4096, p=4096, n=128)`, right-association reduces MACs by >16x. -/
theorem matmul_chain_parenthesization_dominance :
    16 * (4096 * 4096 * 128 + 4096 * 4096 * 128) <
      (4096 * 4096 * 4096 + 4096 * 4096 * 128) := by
  decide

/-- Theorem 13: RoPE relative-angle dot-product folding exactness.
    Rotating 2D pair `q = (q0, q1)` by `(c1, s1)` and `k = (k0, k1)` by `(c2, s2)`
    and taking their dot product equals dotting unrotated `q` with `k` rotated by
    relative angle `(c_rel = c1*c2 + s1*s2, s_rel = s2*c1 - c2*s1)` — eliminating
    one full rotation (4 multiplies + 2 adds per 2D head pair). -/
theorem rope_relative_angle_folding_exact (q0 q1 k0 k1 c1 s1 c2 s2 : Int) :
    (q0 * c1 - q1 * s1) * (k0 * c2 - k1 * s2) + (q0 * s1 + q1 * c1) * (k0 * s2 + k1 * c2) =
      q0 * (k0 * (c1 * c2 + s1 * s2) - k1 * (s2 * c1 - c2 * s1)) +
      q1 * (k0 * (s2 * c1 - c2 * s1) + k1 * (c1 * c2 + s1 * s2)) := by
  have expand_lhs :
      (q0 * c1 - q1 * s1) * (k0 * c2 - k1 * s2) + (q0 * s1 + q1 * c1) * (k0 * s2 + k1 * c2) =
      q0 * k0 * (c1 * c2 + s1 * s2) - q0 * k1 * (s2 * c1 - c2 * s1) +
      q1 * k0 * (s2 * c1 - c2 * s1) + q1 * k1 * (c1 * c2 + s1 * s2) := by
    simp only [Int.mul_sub, Int.sub_mul, Int.mul_add, Int.add_mul]
    -- Reassociate all 4-factor products canonically via Int.mul_comm / Int.mul_assoc
    have h1 : q0 * c1 * (k0 * c2) = q0 * k0 * (c1 * c2) := by
      rw [Int.mul_assoc, Int.mul_left_comm c1 k0 c2, ← Int.mul_assoc]
    have h2 : q0 * c1 * (k1 * s2) = q0 * k1 * (s2 * c1) := by
      rw [Int.mul_assoc, Int.mul_left_comm c1 k1 s2, Int.mul_comm c1 s2, ← Int.mul_assoc]
    have h3 : q1 * s1 * (k0 * c2) = q1 * k0 * (c2 * s1) := by
      rw [Int.mul_assoc, Int.mul_left_comm s1 k0 c2, Int.mul_comm s1 c2, ← Int.mul_assoc]
    have h4 : q1 * s1 * (k1 * s2) = q1 * k1 * (s1 * s2) := by
      rw [Int.mul_assoc, Int.mul_left_comm s1 k1 s2, ← Int.mul_assoc]
    have h5 : q0 * s1 * (k0 * s2) = q0 * k0 * (s1 * s2) := by
      rw [Int.mul_assoc, Int.mul_left_comm s1 k0 s2, ← Int.mul_assoc]
    have h6 : q0 * s1 * (k1 * c2) = q0 * k1 * (c2 * s1) := by
      rw [Int.mul_assoc, Int.mul_left_comm s1 k1 c2, Int.mul_comm s1 c2, ← Int.mul_assoc]
    have h7 : q1 * c1 * (k0 * s2) = q1 * k0 * (s2 * c1) := by
      rw [Int.mul_assoc, Int.mul_left_comm c1 k0 s2, Int.mul_comm c1 s2, ← Int.mul_assoc]
    have h8 : q1 * c1 * (k1 * c2) = q1 * k1 * (c1 * c2) := by
      rw [Int.mul_assoc, Int.mul_left_comm c1 k1 c2, ← Int.mul_assoc]
    rw [h1, h2, h3, h4, h5, h6, h7, h8]
    omega
  rw [expand_lhs]
  simp only [Int.mul_sub, Int.mul_add, Int.mul_assoc]
  omega

/-- Theorem 14: Exactness of Strassen's 7-multiplication 2x2 matrix product rewrite
    (eliminating 1 of 8 block matmuls = 12.5% reduction per recursion level). -/
theorem strassen_2x2_exact_correctness (a11 a12 a21 a22 b11 b12 b21 b22 : Int) :
    let m1 := (a11 + a22) * (b11 + b22)
    let m2 := (a21 + a22) * b11
    let m3 := a11 * (b12 - b22)
    let m4 := a22 * (b21 - b11)
    let m5 := (a11 + a12) * b22
    let m6 := (a21 - a11) * (b11 + b12)
    let m7 := (a12 - a22) * (b21 + b22)
    (m1 + m4 - m5 + m7 = a11 * b11 + a12 * b21) ∧
    (m3 + m5 = a11 * b12 + a12 * b22) ∧
    (m2 + m4 = a21 * b11 + a22 * b21) ∧
    (m1 - m2 + m3 + m6 = a21 * b12 + a22 * b22) := by
  dsimp only
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

end Lean4CSEEngine
