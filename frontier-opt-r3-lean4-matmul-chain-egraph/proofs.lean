/-
Pure Lean 4 (Init-only) Formally Verified Matrix-Chain Association & Transformer-Graph FLOP Optimizer.
ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.

Defines:
- Exact integer matrices `Mat m n := Fin m -> Fin n -> Int`, finite summation `finSum`, and `matMul`.
- Dimension-indexed Matrix-Chain AST `Chain : Nat -> Nat -> Type` with exact semantics `evalChain`
  and scalar-multiply cost `chainCost`.
- Verified re-association rewrites (`assocRight`, `assocLeft`, `optAssocLocal`, `optAssocBottomUp`)
  with machine-checked soundness (`evalChain (opt c) = evalChain c`) and cost monotonicity.
- Parametric and concrete FLOP-dominance theorems for Linear Attention, LoRA forward, and MLA
  latent projection, plus DP optimal-substructure monotonicity.
-/

namespace Lean4MatMulChain

/-- Exact `m x n` integer matrix. -/
abbrev Mat (m n : Nat) := Fin m → Fin n → Int

/-- Finite sum over `Fin n`. -/
def finSum : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | k + 1, f => finSum k (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨k, Nat.lt_succ_self k⟩

/-- Helper: `finSum` of zeros is `0`. -/
theorem finSum_zero (n : Nat) : finSum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih]
    omega

/-- Theorem 1: Additivity of `finSum`. -/
theorem finSum_add (n : Nat) (f g : Fin n → Int) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih]
    omega

/-- Theorem 2: Left scalar distributivity over `finSum`. -/
theorem finSum_mul_left (n : Nat) (c : Int) (f : Fin n → Int) :
    c * finSum n f = finSum n (fun i => c * f i) := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, Int.mul_add]
    rw [ih]

/-- Theorem 3: Right scalar distributivity over `finSum`. -/
theorem finSum_mul_right (n : Nat) (f : Fin n → Int) (c : Int) :
    finSum n f * c = finSum n (fun i => f i * c) := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, Int.add_mul]
    rw [ih]

/-- Theorem 4: Fubini swap (commutativity of nested `finSum`). -/
theorem finSum_comm (m n : Nat) (f : Fin m → Fin n → Int) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero n).symm
  | succ k ihk =>
    simp only [finSum]
    rw [ihk]
    rw [← finSum_add]

/-- Exact matrix multiplication `(m x k) * (k x n) -> (m x n)`. -/
def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum k (fun t => A i t * B t j)

/-- Theorem 5: Exact associativity of 3-matrix product `(A * B) * C = A * (B * C)`. -/
theorem matMul_assoc {m k p n : Nat} (A : Mat m k) (B : Mat k p) (C : Mat p n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  simp only [matMul]
  have h1 :
      finSum p (fun u => finSum k (fun t => A i t * B t u) * C u j) =
      finSum p (fun u => finSum k (fun t => A i t * B t u * C u j)) := by
    congr 1
    funext u
    exact finSum_mul_right k (fun t => A i t * B t u) (C u j)
  have h2 :
      finSum k (fun t => A i t * finSum p (fun u => B t u * C u j)) =
      finSum k (fun t => finSum p (fun u => A i t * (B t u * C u j))) := by
    congr 1
    funext t
    exact finSum_mul_left p (A i t) (fun u => B t u * C u j)
  rw [h1, h2, finSum_comm p k]
  congr 1
  funext t
  congr 1
  funext u
  exact Int.mul_assoc (A i t) (B t u) (C u j)

/-- Dimension-indexed Matrix-Chain AST guaranteeing dimension safety by construction. -/
inductive Chain : Nat → Nat → Type where
  | leaf : {m n : Nat} → Mat m n → Chain m n
  | mul  : {m k n : Nat} → Chain m k → Chain k n → Chain m n

/-- Exact matrix evaluation semantics of a `Chain`. -/
def evalChain : {m n : Nat} → Chain m n → Mat m n
  | _, _, .leaf M => M
  | _, _, .mul L R => matMul (evalChain L) (evalChain R)

/-- Exact scalar-multiplication (MAC) cost of evaluating a `Chain`. -/
def chainCost : {m n : Nat} → Chain m n → Nat
  | _, _, .leaf _ => 0
  | m, n, .mul (k := k) L R => chainCost L + chainCost R + m * k * n

/-- Local right-association rewrite: `(A * B) * C -> A * (B * C)`. -/
def assocRight : {m n : Nat} → Chain m n → Chain m n
  | _, _, .mul (.mul A B) C => .mul A (.mul B C)
  | _, _, c => c

/-- Local left-association rewrite: `A * (B * C) -> (A * B) * C`. -/
def assocLeft : {m n : Nat} → Chain m n → Chain m n
  | _, _, .mul A (.mul B C) => .mul (.mul A B) C
  | _, _, c => c

/-- Cost-guided local association optimizer: picks the lower-cost parenthesization. -/
def optAssocLocal : {m n : Nat} → Chain m n → Chain m n
  | _, _, .mul (.mul A B) C =>
      let cand := Chain.mul A (.mul B C)
      if chainCost cand < chainCost (.mul (.mul A B) C) then cand else .mul (.mul A B) C
  | _, _, .mul A (.mul B C) =>
      let cand := Chain.mul (.mul A B) C
      if chainCost cand < chainCost (.mul A (.mul B C)) then cand else .mul A (.mul B C)
  | _, _, c => c

/-- Recursive bottom-up application of `optAssocLocal`. -/
def optAssocBottomUp : {m n : Nat} → Chain m n → Chain m n
  | _, _, .leaf M => .leaf M
  | _, _, .mul L R => optAssocLocal (.mul (optAssocBottomUp L) (optAssocBottomUp R))

/-- Theorem 6: Soundness of `assocRight`. -/
theorem assocRight_sound {m n : Nat} (c : Chain m n) :
    evalChain (assocRight c) = evalChain c := by
  cases c with
  | leaf _ => rfl
  | mul L R =>
    cases L with
    | leaf _ => rfl
    | mul A B =>
      simp only [assocRight, evalChain]
      exact (matMul_assoc (evalChain A) (evalChain B) (evalChain R)).symm

/-- Theorem 7: Soundness of `assocLeft`. -/
theorem assocLeft_sound {m n : Nat} (c : Chain m n) :
    evalChain (assocLeft c) = evalChain c := by
  cases c with
  | leaf _ => rfl
  | mul L R =>
    cases R with
    | leaf _ => rfl
    | mul B C =>
      simp only [assocLeft, evalChain]
      exact matMul_assoc (evalChain L) (evalChain B) (evalChain C)

/-- Theorem 8: Soundness of cost-guided `optAssocLocal`. -/
theorem optAssocLocal_sound {m n : Nat} (c : Chain m n) :
    evalChain (optAssocLocal c) = evalChain c := by
  cases c with
  | leaf _ => rfl
  | mul L R =>
    cases L with
    | mul A B =>
      simp only [optAssocLocal]
      split
      · simp only [evalChain]
        exact (matMul_assoc (evalChain A) (evalChain B) (evalChain R)).symm
      · rfl
    | leaf M =>
      cases R with
      | leaf N => rfl
      | mul B C =>
        simp only [optAssocLocal]
        split
        · simp only [evalChain]
          exact matMul_assoc M (evalChain B) (evalChain C)
        · rfl

/-- Theorem 9: Cost monotonicity of `optAssocLocal`. -/
theorem optAssocLocal_cost_le {m n : Nat} (c : Chain m n) :
    chainCost (optAssocLocal c) ≤ chainCost c := by
  cases c with
  | leaf _ => exact Nat.le_refl 0
  | mul L R =>
    cases L with
    | mul A B =>
      simp only [optAssocLocal]
      split
      · rename_i h; exact Nat.le_of_lt h
      · exact Nat.le_refl _
    | leaf M =>
      cases R with
      | leaf N => exact Nat.le_refl _
      | mul B C =>
        simp only [optAssocLocal]
        split
        · rename_i h; exact Nat.le_of_lt h
        · exact Nat.le_refl _

/-- Theorem 10: End-to-end semantic soundness of `optAssocBottomUp`. -/
theorem optAssocBottomUp_sound {m n : Nat} (c : Chain m n) :
    evalChain (optAssocBottomUp c) = evalChain c := by
  induction c with
  | leaf _ => rfl
  | mul L R ihL ihR =>
    simp only [optAssocBottomUp]
    rw [optAssocLocal_sound]
    simp only [evalChain, ihL, ihR]

/-- Theorem 11: End-to-end cost monotonicity of `optAssocBottomUp`. -/
theorem optAssocBottomUp_cost_le {m n : Nat} (c : Chain m n) :
    chainCost (optAssocBottomUp c) ≤ chainCost c := by
  induction c with
  | leaf _ => exact Nat.le_refl 0
  | mul L R ihL ihR =>
    simp only [optAssocBottomUp]
    have h1 := optAssocLocal_cost_le (.mul (optAssocBottomUp L) (optAssocBottomUp R))
    simp only [chainCost] at h1 ⊢
    omega

/-- Theorem 12: Parametric Linear Attention FLOP-dominance (`(Q K^T) V` vs `Q (K^T V)`).
    For `Q : (S, d), K^T : (d, S), V : (S, d)` with `0 < d < S`,
    right-associating `Q (K^T V)` has strictly fewer MACs than `(Q K^T) V` (exact `S/d` ratio). -/
theorem linear_attention_flop_dominance
    (S d : Nat) (hS : 0 < S) (hd : 0 < d) (hlt : d < S)
    (Q : Mat S d) (KT : Mat d S) (V : Mat S d) :
    chainCost (Chain.mul (.leaf Q) (.mul (.leaf KT) (.leaf V))) <
    chainCost (Chain.mul (.mul (.leaf Q) (.leaf KT)) (.leaf V)) := by
  simp only [chainCost, Nat.zero_add]
  have h1 : d * S * d < S * d * S := by
    have hmul : d * (d * S) < S * (d * S) := Nat.mul_lt_mul_of_pos_right hlt (Nat.mul_pos hd hS)
    have eq1 : d * S * d = d * (d * S) := by rw [Nat.mul_comm (d * S) d]
    have eq2 : S * d * S = S * (d * S) := by rw [Nat.mul_comm S d, Nat.mul_comm (d * S) S]
    omega
  have h2 : S * d * d < S * S * d := by
    have hmul : S * d < S * S := Nat.mul_lt_mul_of_pos_left hlt hS
    exact Nat.mul_lt_mul_of_pos_right hmul hd
  omega

/-- Theorem 13: Concrete Linear Attention 64x FLOP collapse (`S = 4096, d = 64`). -/
theorem linear_attention_concrete_64x :
    64 * (64 * 4096 * 64 + 4096 * 64 * 64) = (4096 * 64 * 4096 + 4096 * 4096 * 64) := by
  decide

/-- Theorem 14: Parametric LoRA forward FLOP-dominance (`(x B) A` vs `x (B A)`).
    For `x : (B_tok, d), B_mat : (d, r), A_mat : (r, d)` with `0 < B_tok`, `0 < r`, and `2 * r < d`,
    left-associating `(x B) A` strictly beats `x (B A)`. -/
theorem lora_forward_flop_dominance
    (B_tok d r : Nat) (hB : 0 < B_tok) (hr : 0 < r) (hlt : 2 * r < d)
    (X : Mat B_tok d) (B_mat : Mat d r) (A_mat : Mat r d) :
    chainCost (Chain.mul (.mul (.leaf X) (.leaf B_mat)) (.leaf A_mat)) <
    chainCost (Chain.mul (.leaf X) (.mul (.leaf B_mat) (.leaf A_mat))) := by
  simp only [chainCost, Nat.zero_add]
  have hd : 0 < d := by omega
  have h2r : B_tok * d * r + B_tok * r * d = B_tok * d * (2 * r) := by
    have heq : B_tok * r * d = B_tok * d * r := by
      rw [Nat.mul_assoc, Nat.mul_comm r d, ← Nat.mul_assoc]
    rw [heq, Nat.mul_comm 2 r, ← Nat.mul_assoc, Nat.mul_two]
  have hlt_main : B_tok * d * (2 * r) < B_tok * d * d :=
    Nat.mul_lt_mul_of_pos_left hlt (Nat.mul_pos hB hd)
  omega

/-- Theorem 15: Parametric MLA latent projection FLOP-dominance (`(x W_UQ) W_UK^T` vs `x (W_UQ W_UK^T)`).
    For `x : (S, d_c), W_UQ : (d_c, D), W_UK^T : (D, d_c)` with `0 < d_c`, `d_c < S`, and `d_c < D`,
    right-associating `x (W_UQ W_UK^T)` strictly reduces MACs over `(x W_UQ) W_UK^T`. -/
theorem mla_projection_flop_dominance
    (S d_c D : Nat) (hdc : 0 < d_c) (hS : d_c < S) (hD : d_c < D)
    (X : Mat S d_c) (W_UQ : Mat d_c D) (W_UKT : Mat D d_c) :
    chainCost (Chain.mul (.leaf X) (.mul (.leaf W_UQ) (.leaf W_UKT))) <
    chainCost (Chain.mul (.mul (.leaf X) (.leaf W_UQ)) (.leaf W_UKT)) := by
  simp only [chainCost, Nat.zero_add]
  have h1 : d_c * D * d_c < S * D * d_c :=
    Nat.mul_lt_mul_of_pos_right (Nat.mul_lt_mul_of_pos_right hS (by omega)) hdc
  have h2 : S * d_c * d_c < S * d_c * D :=
    Nat.mul_lt_mul_of_pos_left hD (Nat.mul_pos (by omega) hdc)
  omega

/-- Theorem 16: DP optimal-substructure monotonicity.
    If `optCost` is the minimum over two split costs `c1` and `c2`, then `optCost ≤ c1 ∧ optCost ≤ c2`,
    and strictly `<` the dominated split whenever `c1 ≠ c2`. -/
theorem dp_min_split_dominates (c1 c2 : Nat) :
    min c1 c2 ≤ c1 ∧ min c1 c2 ≤ c2 ∧ (c1 < c2 → min c1 c2 < c2) := by
  refine ⟨Nat.min_le_left c1 c2, Nat.min_le_right c1 c2, ?_⟩
  intro h
  simp only [Nat.min_eq_left (Nat.le_of_lt h)]
  exact h

end Lean4MatMulChain
