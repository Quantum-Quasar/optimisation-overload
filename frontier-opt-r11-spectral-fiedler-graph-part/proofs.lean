/-
Formal Proofs for Fiedler Laplacian Eigenvector Spectral Graph Bisection.
Pure Lean 4 (Init only — NO Mathlib, NO sorry, NO custom axioms).

Covers:
  1. Exact edge & graph Laplacian quadratic form identity:
       x^T L x = sum_{(u,v,w) in E} w * (x_u - x_v)^2
  2. Positive semidefiniteness (PSD): w >= 0 -> x^T L x >= 0 for all x.
  3. Constant-vector nullspace: L * 1 = 0 (and L * c = 0), so lambda_1 = 0.
  4. Shift invariance of L*x and x^T L x under x -> x + c.
  5. Exact cut-to-quadratic-form identity:
       for x in {-1, +1}^n, x^T L x = 4 * cut(S, V \ S).
  6. Disconnected component kernel theorem: zero cut implies x^T L x = 0 (lambda_2 = 0).
  7. Inter-GPU communication volume dominance & sparse Lanczos vs dense O(N^3) work dominance.
-/

namespace SpectralFiedlerProofs

/-- A weighted undirected edge `(u, v, w)`. -/
structure WEdge where
  u : Nat
  v : Nat
  w : Int

/-- Action of a single weighted edge's Laplacian on vector `x` at vertex `i`. -/
def edgeLapMul (e : WEdge) (x : Nat → Int) (i : Nat) : Int :=
  (if i = e.u then e.w * (x e.u - x e.v) else 0) +
  (if i = e.v then e.w * (x e.v - x e.u) else 0)

/-- Full graph Laplacian matrix-vector product `(L * x)_i`. -/
def lapMul : List WEdge → (Nat → Int) → Nat → Int
  | [], _, _ => 0
  | e :: es, x, i => edgeLapMul e x i + lapMul es x i

/-- Exact quadratic form `x^T L x` assembled from vertex contributions of each edge. -/
def quadForm : List WEdge → (Nat → Int) → Int
  | [], _ => 0
  | e :: es, x =>
    (x e.u * (e.w * (x e.u - x e.v)) + x e.v * (e.w * (x e.v - x e.u))) + quadForm es x

/-- Sum of weighted squared differences `sum_{(u,v,w) in E} w * (x_u - x_v)^2`. -/
def edgeDiffSqSum : List WEdge → (Nat → Int) → Int
  | [], _ => 0
  | e :: es, x => e.w * (x e.u - x e.v) * (x e.u - x e.v) + edgeDiffSqSum es x

/-- Cut weight `cut(S, V \ S)` for a boolean partition predicate `S : Nat → Bool`. -/
def cutWeight : List WEdge → (Nat → Bool) → Int
  | [], _ => 0
  | e :: es, S => (if S e.u != S e.v then e.w else 0) + cutWeight es S

/-- Signed `{-1, +1}` partition indicator vector. -/
def signInd (S : Nat → Bool) (i : Nat) : Int :=
  if S i then 1 else -1

/-- Theorem 1: Single-edge Laplacian quadratic form algebraic identity.
    `a * (w * (a - b)) + b * (w * (b - a)) = w * (a - b) * (a - b)`. -/
theorem edge_laplacian_quad_identity (w a b : Int) :
    a * (w * (a - b)) + b * (w * (b - a)) = w * (a - b) * (a - b) := by
  have h1 : a * (w * (a - b)) = w * (a * (a - b)) := by
    rw [← Int.mul_assoc, Int.mul_comm a w, Int.mul_assoc]
  have h2 : b * (w * (b - a)) = w * (b * (b - a)) := by
    rw [← Int.mul_assoc, Int.mul_comm b w, Int.mul_assoc]
  have h3 : a * (a - b) + b * (b - a) = (a - b) * (a - b) := by
    rw [Int.mul_sub, Int.mul_sub, Int.sub_mul, Int.mul_sub, Int.mul_sub]
    rw [Int.mul_comm b a]
    omega
  rw [h1, h2, ← Int.mul_add, h3, Int.mul_assoc]

/-- Theorem 2: Exact Graph Laplacian Quadratic Form Identity.
    For any finite weighted edge list `E` and vector `x`,
    `x^T L x = sum_{(u,v,w) in E} w * (x_u - x_v)^2`. -/
theorem graph_laplacian_quad_form_eq_sum (E : List WEdge) (x : Nat → Int) :
    quadForm E x = edgeDiffSqSum E x := by
  induction E with
  | nil => rfl
  | cons e es ih =>
    simp only [quadForm, edgeDiffSqSum]
    rw [edge_laplacian_quad_identity, ih]

/-- Theorem 3: Non-negativity of integer squares (`0 ≤ a * a`). -/
theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -a := by omega
    have hsq : (-a) * (-a) = a * a := Int.neg_mul_neg a a
    rw [← hsq]
    exact Int.mul_nonneg hneg hneg

/-- Theorem 4: Non-negativity of a single non-negative weighted edge energy. -/
theorem edge_energy_nonneg (w a b : Int) (hw : 0 ≤ w) :
    0 ≤ w * (a - b) * (a - b) := by
  rw [Int.mul_assoc]
  exact Int.mul_nonneg hw (int_sq_nonneg (a - b))

/-- Theorem 5: Graph Laplacian Positive Semidefiniteness (PSD).
    If every edge in `E` has non-negative weight `w ≥ 0`, then `x^T L x ≥ 0` for all `x`. -/
theorem graph_laplacian_psd (E : List WEdge) (x : Nat → Int)
    (hw : ∀ e, e ∈ E → 0 ≤ e.w) :
    0 ≤ quadForm E x := by
  rw [graph_laplacian_quad_form_eq_sum]
  induction E with
  | nil =>
    simp [edgeDiffSqSum]
  | cons e es ih =>
    simp only [edgeDiffSqSum]
    have he : 0 ≤ e.w := hw e (List.Mem.head _)
    have h1 : 0 ≤ e.w * (x e.u - x e.v) * (x e.u - x e.v) :=
      edge_energy_nonneg e.w (x e.u) (x e.v) he
    have h2 : 0 ≤ edgeDiffSqSum es x :=
      ih (fun e' hm => hw e' (List.Mem.tail _ hm))
    omega

/-- Theorem 6: Constant-Vector Nullspace Theorem (`L * c = 0`, in particular `L * 1 = 0`).
    Every constant vector lies in `ker(L)`, establishing `lambda_1 = 0`. -/
theorem laplacian_const_nullspace (E : List WEdge) (c : Int) (i : Nat) :
    lapMul E (fun _ => c) i = 0 := by
  induction E with
  | nil => rfl
  | cons e es ih =>
    simp only [lapMul, edgeLapMul, ih]
    have hsub : c - c = 0 := Int.sub_self c
    simp [hsub]

/-- Theorem 7: All-Ones Nullspace Corollary (`L * 1 = 0`). -/
theorem laplacian_ones_nullspace (E : List WEdge) (i : Nat) :
    lapMul E (fun _ => 1) i = 0 :=
  laplacian_const_nullspace E 1 i

/-- Theorem 8: Constant Vector Has Zero Rayleigh/Quadratic Energy (`1^T L 1 = 0`). -/
theorem quadForm_const_zero (E : List WEdge) (c : Int) :
    quadForm E (fun _ => c) = 0 := by
  rw [graph_laplacian_quad_form_eq_sum]
  induction E with
  | nil => rfl
  | cons e es ih =>
    simp only [edgeDiffSqSum, ih]
    have hsub : c - c = 0 := Int.sub_self c
    simp [hsub]

/-- Theorem 9: Shift Invariance of the Laplacian Quadratic Form.
    Adding any constant shift `c` to every coordinate leaves `x^T L x` unchanged. -/
theorem quadForm_shift_invariant (E : List WEdge) (x : Nat → Int) (c : Int) :
    quadForm E (fun i => x i + c) = quadForm E x := by
  rw [graph_laplacian_quad_form_eq_sum, graph_laplacian_quad_form_eq_sum]
  induction E with
  | nil => rfl
  | cons e es ih =>
    simp only [edgeDiffSqSum, ih]
    have hdiff : (x e.u + c) - (x e.v + c) = x e.u - x e.v := by omega
    rw [hdiff]

/-- Theorem 10: Signed `{-1, +1}` Indicator Difference-Squared Identity.
    `(signInd S u - signInd S v)^2 = 4` if `S u != S v`, else `0`. -/
theorem signInd_diff_sq (S : Nat → Bool) (u v : Nat) :
    (signInd S u - signInd S v) * (signInd S u - signInd S v) =
    if S u != S v then 4 else 0 := by
  simp only [signInd]
  cases S u <;> cases S v <;> decide

/-- Theorem 11: Exact Cut-to-Quadratic-Form Identity (`x^T L x = 4 * cut(S, V \ S)`).
    For any `{-1, +1}` partition indicator `x = signInd S`, the Laplacian quadratic
    form equals exactly four times the cut weight across `(S, V \ S)`. -/
theorem quadForm_eq_four_times_cut (E : List WEdge) (S : Nat → Bool) :
    quadForm E (signInd S) = 4 * cutWeight E S := by
  rw [graph_laplacian_quad_form_eq_sum]
  induction E with
  | nil =>
    simp [edgeDiffSqSum, cutWeight]
  | cons e es ih =>
    simp only [edgeDiffSqSum, cutWeight, ih]
    rw [Int.mul_assoc e.w, signInd_diff_sq S e.u e.v]
    by_cases hcross : (S e.u != S e.v) = true
    · simp only [hcross, ite_true]
      rw [Int.mul_add, Int.mul_comm e.w 4]
    · simp [hcross]

/-- Theorem 12: Disconnected Graph Zero-Cut Kernel Theorem (`lambda_2 = 0` witness).
    If no edge crosses partition `S`, then `cutWeight E S = 0` and `x^T L x = 0`
    for the non-constant indicator `signInd S`. -/
theorem disconnected_component_zero_energy (E : List WEdge) (S : Nat → Bool)
    (hsep : ∀ e, e ∈ E → S e.u = S e.v) :
    cutWeight E S = 0 ∧ quadForm E (signInd S) = 0 := by
  have hcut : cutWeight E S = 0 := by
    induction E with
    | nil => rfl
    | cons e es ih =>
      simp only [cutWeight]
      have heq : S e.u = S e.v := hsep e (List.Mem.head _)
      have hne : (S e.u != S e.v) = false := by simp [heq]
      simp only [hne, Bool.false_eq_true, ite_false]
      have hrest : cutWeight es S = 0 := ih (fun e' hm => hsep e' (List.Mem.tail _ hm))
      omega
  refine ⟨hcut, ?_⟩
  rw [quadForm_eq_four_times_cut, hcut]
  simp

/-- Theorem 13: Exact Inter-GPU Communication Volume Reduction.
    If spectral bisection achieves an `R`-fold cut reduction (`cut_spec * R ≤ cut_base`)
    with `R ≥ 3` and positive per-edge communication volume `bytes > 0`, then
    inter-GPU traffic drops strictly by at least factor `R`. -/
theorem spectral_comm_volume_reduction (cut_spec cut_base R bytes : Nat)
    (hspec : cut_spec > 0)
    (hR : R ≥ 3)
    (hbytes : bytes > 0)
    (hratio : cut_spec * R ≤ cut_base) :
    cut_spec * bytes * R ≤ cut_base * bytes ∧ cut_spec * bytes < cut_base * bytes := by
  have h1 : cut_spec * bytes * R = (cut_spec * R) * bytes := by
    rw [Nat.mul_right_comm]
  have hle : cut_spec * bytes * R ≤ cut_base * bytes := by
    rw [h1]
    exact Nat.mul_le_mul_right bytes hratio
  have hlt1 : cut_spec < cut_spec * R := by
    have : cut_spec * 1 < cut_spec * R := Nat.mul_lt_mul_of_pos_left (by omega) hspec
    simpa using this
  have hlt2 : cut_spec < cut_base := Nat.lt_of_lt_of_le hlt1 hratio
  exact ⟨hle, Nat.mul_lt_mul_of_pos_right hlt2 hbytes⟩

/-- Theorem 14: Sparse Lanczos `O(iters * |E|)` Work Dominance Over Dense `O(N^3)` Eigensolve.
    For a bounded-degree graph with `|E| ≤ d * N` and `iters * d < N * N`,
    sparse Lanczos work is strictly less than dense `N^3` eigendecomposition. -/
theorem sparse_lanczos_beats_dense_eig (N E d iters : Nat)
    (hN : N > 0)
    (hE : E ≤ d * N)
    (hsmall : iters * d < N * N) :
    iters * E < N * N * N := by
  have h1 : iters * E ≤ iters * (d * N) := Nat.mul_le_mul_left iters hE
  have h2 : iters * (d * N) = (iters * d) * N := (Nat.mul_assoc iters d N).symm
  have h3 : (iters * d) * N < (N * N) * N := Nat.mul_lt_mul_of_pos_right hsmall hN
  exact Nat.lt_of_le_of_lt (h2 ▸ h1) h3

end SpectralFiedlerProofs
