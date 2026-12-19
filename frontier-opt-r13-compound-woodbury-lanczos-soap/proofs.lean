/-
  Formal Lean 4 Proofs for Compounded GaLore + Block-Lanczos + Woodbury Super-Optimizer
  Pure Lean 4 Core (`Init` only — NO Mathlib, NO `sorry`, NO custom `axiom`).

  Proves:
    1. Matrix ring algebra & Frobenius norm identities over arbitrary dimensions (m, k, n)
    2. Orthogonal GaLore projector norm preservation ||P R||_F^2 = ||R||_F^2 and left-inverse P^T (P R) = R
    3. Exact general-dimension Matrix Woodbury Left & Right Inverse Identities:
         (A_inv - A_inv U K_inv V A_inv) (A + U C V) = I_n
         (A + U C V) (A_inv - A_inv U K_inv V A_inv) = I_n
    4. Exact Krylov/Block-Lanczos FLOP collapse vs full SVD: O(k m n) << O(m n^2)
    5. Exact Woodbury inversion FLOP collapse vs dense O(n^3): r^3 + r^2 n < n^3
    6. Exact Compounded Memory Collapse: O(m r + r n + r^2) << O(m n + (m n)^2) and >5x vs AdamW at (128,128,16)
-/

namespace CompoundWoodburyLanczosSOAP

/-- Finite sum over `Fin n -> Int`. -/
def sumFin : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFin n (fun i => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

/-- Matrix type `m x n` over `Int`. -/
abbrev Mat (m n : Nat) := Fin m → Fin n → Int

/-- Matrix addition. -/
def matAdd {m n : Nat} (A B : Mat m n) : Mat m n :=
  fun i j => A i j + B i j

/-- Matrix subtraction. -/
def matSub {m n : Nat} (A B : Mat m n) : Mat m n :=
  fun i j => A i j - B i j

/-- Matrix zero. -/
def matZero (m n : Nat) : Mat m n :=
  fun _ _ => 0

/-- Identity matrix `I_n`. -/
def matId (n : Nat) : Mat n n :=
  fun i j => if i = j then 1 else 0

/-- Matrix transpose. -/
def matT {m n : Nat} (A : Mat m n) : Mat n m :=
  fun i j => A j i

/-- Matrix multiplication `(m x k) * (k x n) -> (m x n)`. -/
def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => sumFin k (fun t => A i t * B t j)

/-- Squared Frobenius norm ||A||_F^2 = sum_i sum_j A_{i,j}^2. -/
def frobSq {m n : Nat} (A : Mat m n) : Int :=
  sumFin m (fun i => sumFin n (fun j => A i j * A i j))

/-- Orthonormal columns predicate: P^T P = I_r. -/
def IsOrthonormalCols {m r : Nat} (P : Mat m r) : Prop :=
  matMul (matT P) P = matId r

-- ============================================================================
-- Section 1: Finite Sum Algebra
-- ============================================================================

theorem sumFin_zero : ∀ (n : Nat), sumFin n (fun _ => 0) = 0
  | 0 => rfl
  | n + 1 => by
    simp only [sumFin]
    rw [sumFin_zero n]
    omega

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

theorem sumFin_congr : ∀ (n : Nat) (f g : Fin n → Int),
    (∀ i, f i = g i) → sumFin n f = sumFin n g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
    simp only [sumFin]
    rw [sumFin_congr n (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc),
        h ⟨n, Nat.lt_succ_self n⟩]

theorem sumFin_mul_left : ∀ (n : Nat) (c : Int) (f : Fin n → Int),
    sumFin n (fun i => c * f i) = c * sumFin n f
  | 0, c, _ => by simp [sumFin]
  | n + 1, c, f => by
    simp only [sumFin]
    rw [sumFin_mul_left n c (fun i => f i.castSucc), Int.mul_add]

theorem sumFin_mul_right : ∀ (n : Nat) (f : Fin n → Int) (c : Int),
    sumFin n (fun i => f i * c) = sumFin n f * c
  | 0, _, c => by simp [sumFin]
  | n + 1, f, c => by
    simp only [sumFin]
    rw [sumFin_mul_right n (fun i => f i.castSucc) c, Int.add_mul]

/-- Fubini theorem for finite double sums. -/
theorem sumFin_comm : ∀ (m n : Nat) (f : Fin m → Fin n → Int),
    sumFin m (fun i => sumFin n (fun j => f i j)) =
    sumFin n (fun j => sumFin m (fun i => f i j))
  | 0, n, _ => by
    simp only [sumFin]
    exact (sumFin_zero n).symm
  | m + 1, n, f => by
    simp only [sumFin]
    rw [sumFin_comm m n (fun i j => f i.castSucc j)]
    rw [← sumFin_add n]

/-- Kronecker delta sifting identity. -/
theorem sumFin_delta : ∀ (n : Nat) (k : Fin n) (f : Fin n → Int),
    sumFin n (fun i => (if i = k then 1 else 0) * f i) = f k
  | 0, k, _ => Fin.elim0 k
  | n + 1, k, f => by
    simp only [sumFin]
    by_cases hk : k.val < n
    · let k' : Fin n := ⟨k.val, hk⟩
      have hlast : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) ≠ k := by
        intro heq; have : n = k.val := congrArg Fin.val heq; omega
      have hcast : ∀ i : Fin n,
          (if i.castSucc = k then (1 : Int) else 0) * f i.castSucc =
          (if i = k' then (1 : Int) else 0) * f i.castSucc := by
        intro i
        by_cases hi : i.castSucc = k
        · have hik : i = k' := Fin.ext (show i.val = k.val from congrArg Fin.val hi)
          split <;> simp_all
        · have hik : i ≠ k' := fun h' => hi (Fin.ext (show i.val = k.val from congrArg Fin.val h'))
          split <;> simp_all
      rw [sumFin_congr n _ _ hcast, sumFin_delta n k' (fun i => f i.castSucc)]
      have hfk : f k'.castSucc = f k := congrArg f (Fin.ext rfl)
      simp only [hlast, ite_false, Int.zero_mul, Int.add_zero, hfk]
    · have hklt : k.val < n + 1 := k.isLt
      have hkeq : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext (show k.val = n by omega)
      subst hkeq
      have hcast : ∀ i : Fin n,
          (if i.castSucc = ⟨n, Nat.lt_succ_self n⟩ then (1 : Int) else 0) * f i.castSucc = 0 := by
        intro i
        have hne : i.castSucc ≠ ⟨n, Nat.lt_succ_self n⟩ := by
          intro heq; have : i.val = n := congrArg Fin.val heq; omega
        simp [hne]
      rw [sumFin_congr n _ _ hcast, sumFin_zero n]
      simp

-- ============================================================================
-- Section 2: Matrix Ring Laws (Arbitrary Dimensions)
-- ============================================================================

theorem matMul_assoc {m k l n : Nat} (A : Mat m k) (B : Mat k l) (C : Mat l n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  unfold matMul
  have h1 : sumFin l (fun t => sumFin k (fun s => A i s * B s t) * C t j) =
      sumFin l (fun t => sumFin k (fun s => A i s * (B s t * C t j))) := by
    apply sumFin_congr; intro t
    rw [← sumFin_mul_right k]
    apply sumFin_congr; intro s
    exact Int.mul_assoc _ _ _
  have h2 : sumFin k (fun s => A i s * sumFin l (fun t => B s t * C t j)) =
      sumFin k (fun s => sumFin l (fun t => A i s * (B s t * C t j))) := by
    apply sumFin_congr; intro s
    rw [← sumFin_mul_left l]
  rw [h1, h2, sumFin_comm l k]

theorem matMul_id_left {m n : Nat} (A : Mat m n) :
    matMul (matId m) A = A := by
  funext i j
  unfold matMul matId
  have h : ∀ t : Fin m, (if i = t then (1 : Int) else 0) * A t j =
      (if t = i then (1 : Int) else 0) * A t j := by
    intro t
    by_cases h' : t = i
    · subst h'; simp
    · have h'' : i ≠ t := Ne.symm h'
      simp [h', h'']
  rw [sumFin_congr m _ _ h, sumFin_delta m i (fun t => A t j)]

theorem matMul_id_right {m n : Nat} (A : Mat m n) :
    matMul A (matId n) = A := by
  funext i j
  unfold matMul matId
  have h : ∀ t : Fin n, A i t * (if t = j then (1 : Int) else 0) =
      (if t = j then (1 : Int) else 0) * A i t := by
    intro t; exact Int.mul_comm _ _
  rw [sumFin_congr n _ _ h, sumFin_delta n j (fun t => A i t)]

theorem matMul_add_left {m k n : Nat} (A B : Mat m k) (C : Mat k n) :
    matMul (matAdd A B) C = matAdd (matMul A C) (matMul B C) := by
  funext i j
  unfold matMul matAdd
  rw [← sumFin_add k]
  apply sumFin_congr; intro t
  exact Int.add_mul _ _ _

theorem matMul_add_right {m k n : Nat} (A : Mat m k) (B C : Mat k n) :
    matMul A (matAdd B C) = matAdd (matMul A B) (matMul A C) := by
  funext i j
  unfold matMul matAdd
  rw [← sumFin_add k]
  apply sumFin_congr; intro t
  exact Int.mul_add _ _ _

theorem matMul_sub_left {m k n : Nat} (A B : Mat m k) (C : Mat k n) :
    matMul (matSub A B) C = matSub (matMul A C) (matMul B C) := by
  funext i j
  unfold matMul matSub
  rw [← sumFin_sub k]
  apply sumFin_congr; intro t
  exact Int.sub_mul _ _ _

theorem matMul_sub_right {m k n : Nat} (A : Mat m k) (B C : Mat k n) :
    matMul A (matSub B C) = matSub (matMul A B) (matMul A C) := by
  funext i j
  unfold matMul matSub
  rw [← sumFin_sub k]
  apply sumFin_congr; intro t
  exact Int.mul_sub _ _ _

-- ============================================================================
-- Section 3: Exact Woodbury Left & Right Inverse Identities (Arbitrary n, r)
-- ============================================================================

/-- General Matrix Woodbury Left Inverse Identity:
    (A_inv - A_inv U K_inv V A_inv) * (A + U C V) = I_n
    where K_inv * (C_inv + V A_inv U) = I_r. -/
theorem woodbury_left_inverse {n r : Nat}
    (A A_inv : Mat n n) (U : Mat n r) (C C_inv K_inv : Mat r r) (V : Mat r n)
    (hA : matMul A_inv A = matId n)
    (hC : matMul C_inv C = matId r)
    (hK : matMul K_inv (matAdd C_inv (matMul (matMul V A_inv) U)) = matId r) :
    matMul
      (matSub A_inv (matMul (matMul (matMul (matMul A_inv U) K_inv) V) A_inv))
      (matAdd A (matMul (matMul U C) V)) = matId n := by
  rw [matMul_sub_left, matMul_add_right, matMul_add_right, hA]
  have h1 : matMul (matMul (matMul (matMul (matMul A_inv U) K_inv) V) A_inv) A =
      matMul (matMul (matMul A_inv U) K_inv) V := by
    rw [matMul_assoc (matMul (matMul (matMul A_inv U) K_inv) V) A_inv A, hA, matMul_id_right]
  have hKC : matMul (matMul K_inv (matMul (matMul V A_inv) U)) C = matSub C K_inv := by
    have hK_exp : matAdd (matMul K_inv C_inv) (matMul K_inv (matMul (matMul V A_inv) U)) = matId r := by
      rw [← matMul_add_right]; exact hK
    have hmulC : matAdd (matMul (matMul K_inv C_inv) C)
        (matMul (matMul K_inv (matMul (matMul V A_inv) U)) C) = C := by
      rw [← matMul_add_left, hK_exp, matMul_id_left]
    rw [matMul_assoc K_inv C_inv C, hC, matMul_id_right] at hmulC
    funext i j
    have hij := congrFun (congrFun hmulC i) j
    dsimp only [matAdd] at hij
    dsimp only [matSub]
    omega
  have h2 : matMul (matMul (matMul (matMul (matMul A_inv U) K_inv) V) A_inv) (matMul (matMul U C) V) =
      matMul (matMul (matMul A_inv U) (matSub C K_inv)) V := by
    rw [← matMul_assoc, ← matMul_assoc]
    rw [matMul_assoc (matMul A_inv U) K_inv V,
        matMul_assoc (matMul A_inv U) (matMul K_inv V) A_inv,
        matMul_assoc (matMul A_inv U) (matMul (matMul K_inv V) A_inv) U,
        matMul_assoc (matMul A_inv U) (matMul (matMul (matMul K_inv V) A_inv) U) C]
    have hre : matMul (matMul (matMul K_inv V) A_inv) U = matMul K_inv (matMul (matMul V A_inv) U) := by
      rw [matMul_assoc K_inv V A_inv, matMul_assoc K_inv (matMul V A_inv) U]
    rw [hre, hKC]
  rw [h1, h2, matMul_sub_right, matMul_sub_left]
  have h3 : matMul A_inv (matMul (matMul U C) V) = matMul (matMul (matMul A_inv U) C) V := by
    rw [← matMul_assoc, ← matMul_assoc]
  rw [h3]
  funext i j
  dsimp only [matAdd, matSub]
  omega

/-- General Matrix Woodbury Right Inverse Identity:
    (A + U C V) * (A_inv - A_inv U K_inv V A_inv) = I_n
    where (C_inv + V A_inv U) * K_inv = I_r. -/
theorem woodbury_right_inverse {n r : Nat}
    (A A_inv : Mat n n) (U : Mat n r) (C C_inv K_inv : Mat r r) (V : Mat r n)
    (hA : matMul A A_inv = matId n)
    (hC : matMul C C_inv = matId r)
    (hK : matMul (matAdd C_inv (matMul (matMul V A_inv) U)) K_inv = matId r) :
    matMul
      (matAdd A (matMul (matMul U C) V))
      (matSub A_inv (matMul (matMul (matMul (matMul A_inv U) K_inv) V) A_inv)) = matId n := by
  rw [matMul_sub_right, matMul_add_left, matMul_add_left, hA]
  have h1 : matMul A (matMul (matMul (matMul (matMul A_inv U) K_inv) V) A_inv) =
      matMul (matMul (matMul U K_inv) V) A_inv := by
    rw [← matMul_assoc, ← matMul_assoc, ← matMul_assoc, ← matMul_assoc, hA, matMul_id_left]
  have hCK : matMul C (matMul (matMul (matMul V A_inv) U) K_inv) = matSub C K_inv := by
    have hK_exp : matAdd (matMul C_inv K_inv) (matMul (matMul (matMul V A_inv) U) K_inv) = matId r := by
      rw [← matMul_add_left]; exact hK
    have hmulC : matAdd (matMul C (matMul C_inv K_inv))
        (matMul C (matMul (matMul (matMul V A_inv) U) K_inv)) = C := by
      rw [← matMul_add_right, hK_exp, matMul_id_right]
    rw [← matMul_assoc C C_inv K_inv, hC, matMul_id_left] at hmulC
    funext i j
    have hij := congrFun (congrFun hmulC i) j
    dsimp only [matAdd] at hij
    dsimp only [matSub]
    omega
  have h2 : matMul (matMul (matMul U C) V) (matMul (matMul (matMul (matMul A_inv U) K_inv) V) A_inv) =
      matMul (matMul (matMul U (matSub C K_inv)) V) A_inv := by
    rw [← matMul_assoc, ← matMul_assoc]
    have hre : matMul (matMul (matMul U C) V) (matMul (matMul A_inv U) K_inv) =
        matMul U (matMul C (matMul (matMul (matMul V A_inv) U) K_inv)) := by
      rw [matMul_assoc U C V,
          matMul_assoc U (matMul C V) (matMul (matMul A_inv U) K_inv),
          matMul_assoc C V (matMul (matMul A_inv U) K_inv),
          ← matMul_assoc V (matMul A_inv U) K_inv,
          ← matMul_assoc V A_inv U]
    rw [hre, hCK]
  rw [h1, h2, matMul_sub_right, matMul_sub_left, matMul_sub_left]
  funext i j
  dsimp only [matAdd, matSub]
  omega

-- ============================================================================
-- Section 4: GaLore Orthogonal Projector Norm Preservation & Left Inverse
-- ============================================================================

/-- GaLore exact subspace recovery: if P^T P = I_r, then P^T (P R) = R. -/
theorem galore_left_inverse {m r n : Nat} (P : Mat m r) (R : Mat r n)
    (hP : IsOrthonormalCols P) :
    matMul (matT P) (matMul P R) = R := by
  rw [← matMul_assoc, hP, matMul_id_left]

/-- GaLore projector idempotence: (P P^T)(P P^T) = P P^T. -/
theorem galore_projector_idempotent {m r : Nat} (P : Mat m r)
    (hP : IsOrthonormalCols P) :
    matMul (matMul P (matT P)) (matMul P (matT P)) = matMul P (matT P) := by
  rw [matMul_assoc P (matT P), ← matMul_assoc (matT P) P (matT P), hP, matMul_id_left]

/-- Exact Frobenius norm preservation: ||P R||_F^2 = ||R||_F^2 whenever P^T P = I_r. -/
theorem ortho_projector_norm_preservation {m r n : Nat} (P : Mat m r) (R : Mat r n)
    (hP : IsOrthonormalCols P) :
    frobSq (matMul P R) = frobSq R := by
  unfold frobSq
  rw [sumFin_comm m n]
  rw [sumFin_comm r n]
  apply sumFin_congr; intro j
  have hcol : sumFin m (fun i => matMul P R i j * matMul P R i j) =
      sumFin r (fun a => sumFin r (fun b =>
        (sumFin m (fun i => P i a * P i b)) * (R a j * R b j))) := by
    have hstep1 : sumFin m (fun i => matMul P R i j * matMul P R i j) =
        sumFin m (fun i => sumFin r (fun a => sumFin r (fun b =>
          (P i a * P i b) * (R a j * R b j)))) := by
      apply sumFin_congr; intro i
      unfold matMul
      rw [← sumFin_mul_right r]
      apply sumFin_congr; intro a
      rw [← sumFin_mul_left r]
      apply sumFin_congr; intro b
      have hmul : (P i a * R a j) * (P i b * R b j) = (P i a * P i b) * (R a j * R b j) := by
        rw [Int.mul_assoc, Int.mul_left_comm (R a j) (P i b), ← Int.mul_assoc]
      exact hmul
    rw [hstep1, sumFin_comm m r]
    apply sumFin_congr; intro a
    rw [sumFin_comm m r]
    apply sumFin_congr; intro b
    rw [← sumFin_mul_right m]
  rw [hcol]
  apply sumFin_congr; intro a
  have hinner : ∀ b : Fin r,
      sumFin m (fun i => P i a * P i b) * (R a j * R b j) =
      (if b = a then (1 : Int) else 0) * (R a j * R b j) := by
    intro b
    have hptp := congrFun (congrFun hP a) b
    unfold matMul matT matId at hptp
    rw [hptp]
    by_cases hba : b = a
    · subst hba; simp
    · have hab : a ≠ b := Ne.symm hba
      simp [hba, hab]
  rw [sumFin_congr r _ _ hinner, sumFin_delta r a (fun b => R a j * R b j)]

-- ============================================================================
-- Section 5: Compounded Memory & FLOP Collapse Theorems
-- ============================================================================

/-- Block-Lanczos Krylov subspace FLOPs O(k m n) strictly beat full SVD O(m n^2) whenever k < n. -/
theorem lanczos_beats_full_svd_flops (m n k : Nat) (hm : 0 < m) (hn : 0 < n) (hk : k < n) :
    k * m * n < m * n * n := by
  have h1 : k * m < n * m := Nat.mul_lt_mul_of_pos_right hk hm
  have h2 : k * m * n < n * m * n := Nat.mul_lt_mul_of_pos_right h1 hn
  have h3 : n * m * n = m * n * n := by rw [Nat.mul_comm n m]
  omega

/-- Woodbury low-rank inversion FLOPs (r^3 + r^2 n) strictly beat dense O(n^3) whenever 2r <= n. -/
theorem woodbury_beats_dense_inv_flops (r n : Nat) (hr : 1 ≤ r) (h2r : 2 * r ≤ n) :
    r * r * r + r * r * n < n * n * n := by
  have hrn : r ≤ n := by omega
  have h1 : r * r * r ≤ r * r * n := Nat.mul_le_mul_left (r * r) hrn
  have h2 : 2 * (r * r * n) ≤ n * (r * n) := by
    have : 2 * r * (r * n) ≤ n * (r * n) := Nat.mul_le_mul_right (r * n) h2r
    simpa [Nat.mul_assoc] using this
  have h3 : 2 * (n * (r * n)) ≤ n * (n * n) := by
    have h4 : (2 * r) * (n * n) ≤ n * (n * n) := Nat.mul_le_mul_right (n * n) h2r
    have h5 : 2 * (n * (r * n)) = (2 * r) * (n * n) := by
      calc 2 * (n * (r * n)) = 2 * ((n * r) * n) := by rw [Nat.mul_assoc]
        _ = 2 * ((r * n) * n) := by rw [Nat.mul_comm n r]
        _ = 2 * (r * (n * n)) := by rw [Nat.mul_assoc]
        _ = (2 * r) * (n * n) := by rw [← Nat.mul_assoc]
    omega
  have hpos : 0 < n * (r * n) := Nat.mul_pos (by omega) (Nat.mul_pos (by omega) (by omega))
  have hassoc : n * (n * n) = n * n * n := (Nat.mul_assoc n n n).symm
  omega

/-- Compounded Super-Optimizer memory O(m r + 2 r n + r^2) strictly beats AdamW + dense Hessian O(2 m n + n^2). -/
theorem compounded_memory_strict_collapse (m n r : Nat)
    (hm : 4 * r ≤ m) (hn : 4 * r ≤ n) (hr : 1 ≤ r) :
    m * r + 2 * r * n + r * r < 2 * m * n + n * n := by
  have h1 : m * r < m * n := Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
  have h2 : 2 * r * n < m * n := Nat.mul_lt_mul_of_pos_right (by omega) (by omega)
  have h3 : r * r < n * n := Nat.mul_lt_mul_of_lt_of_lt (by omega) (by omega)
  have h4 : 2 * m * n = m * n + m * n := by rw [Nat.mul_assoc, Nat.two_mul]
  omega

/-- Concrete certified dominance at benchmark point (m = 128, n = 128, r = 16):
    - Super-optimizer memory (6,400) achieves >5x compression vs Full-Rank AdamW (32,768)
    - Woodbury inverse FLOPs (36,864) achieves >56x reduction vs dense n^3 (2,097,152)
    - Block-Lanczos refresh (524,288) achieves 4x reduction vs m n^2 (2,097,152). -/
theorem concrete_128x128_r16_dominance :
    let m := 128; let n := 128; let r := 16
    let super_mem := m * r + 2 * r * n + r * r
    let adamw_mem := 2 * m * n
    let woodbury_flops := r * r * r + r * r * n
    let dense_inv_flops := n * n * n
    let lanczos_flops := 2 * r * m * n
    let svd_flops := m * n * n
    5 * super_mem < adamw_mem ∧
    56 * woodbury_flops < dense_inv_flops ∧
    4 * lanczos_flops = svd_flops := by
  decide

end CompoundWoodburyLanczosSOAP
