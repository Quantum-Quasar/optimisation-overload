/-
  Machine-Checked Lean 4 Proofs for Shrivastava-Li Asymmetric LSH (ALSH)
  for Maximum Inner Product Search (MIPS) & Multi-Table SimHash LSH.

  Pure Lean 4 core (`Init` only — ZERO Mathlib, ZERO sorry, ZERO custom axioms).
-/

namespace ALSHMips

/-! ### 1. Asymmetric Padding Inner-Product Preservation & Norm Equalization -/

/-- Exact dot product of two integer lists (truncating at shorter length). -/
def dotList : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotList xs ys

/-- Zero vector of length `m`. -/
def zeros : Nat → List Int
  | 0 => []
  | n + 1 => 0 :: zeros n

/-- Auxiliary lemma: dot product with all-zeros list is identically 0. -/
theorem dotList_zeros (xs : List Int) :
    dotList xs (zeros xs.length) = 0 := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp [zeros, dotList, ih]

/-- Auxiliary lemma: dot product distributes over equal-length list concatenation. -/
theorem dotList_append (xs ys a b : List Int) (hlen : xs.length = ys.length) :
    dotList (xs ++ a) (ys ++ b) = dotList xs ys + dotList a b := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => simp [dotList]
    | cons _ _ => simp at hlen
  | cons x xt ih =>
    cases ys with
    | nil => simp at hlen
    | cons y yt =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
      simp only [List.cons_append, dotList, ih yt hlen]
      omega

/-- Theorem 1: Exact Sign-ALSH inner-product preservation (`<P(k), Q(q)> = <k, q>`).
    Appending any asymmetric norm-equalizing coordinates `pad` to `k` and matching zeros to `q`
    preserves the inner product identically. -/
theorem sign_alsh_inner_product_preservation
    (k q pad : List Int)
    (hlen : k.length = q.length) :
    dotList (k ++ pad) (q ++ zeros pad.length) = dotList k q := by
  rw [dotList_append k q pad (zeros pad.length) hlen, dotList_zeros pad]
  omega

/-- Repeated squaring `x^(2^m)` over Int. -/
def pow2Iter (x : Int) : Nat → Int
  | 0 => x
  | m + 1 =>
    let p := pow2Iter x m
    p * p

/-- Scaled asymmetric padding norm-squared sum `∑_{j=0}^{m-1} (1 - 2 * x^(2^j))^2`
    (equals `4 * ∑_{j=0}^{m-1} (1/2 - ||k||^(2^(j+1)))^2` with `x = ||k||^2`). -/
def scaledPadNormSq (x : Int) : Nat → Int
  | 0 => 0
  | m + 1 =>
    let p := pow2Iter x m
    scaledPadNormSq x m + (1 - 2 * p) * (1 - 2 * p)

/-- Theorem 2: Single-step Shrivastava-Li telescoping identity (`4x + (1 - 2x)^2 = 1 + 4x^2`). -/
theorem alsh_telescoping_step (x : Int) :
    4 * x + (1 - 2 * x) * (1 - 2 * x) = 1 + 4 * (x * x) := by
  simp only [Int.mul_sub, Int.sub_mul, Int.one_mul, Int.mul_one]
  have h1 : 2 * x * (2 * x) = 4 * (x * x) := by
    have ha : 2 * x * (2 * x) = 2 * 2 * (x * x) := by
      simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
    rw [ha]
    omega
  rw [h1]
  omega

/-- Theorem 3: Exact Shrivastava-Li norm-equalization theorem for arbitrary padding depth `m`.
    Proves `4 * ||k||^2 + 4 * ∑_{j=0}^{m-1} (1/2 - ||k||^(2^(j+1)))^2 = m + 4 * ||k||^(2^(m+1))`,
    i.e. `||P(k)||^2 = m/4 + ||k||^(2^(m+1))`, converging exponentially to constant `m/4`! -/
theorem alsh_norm_equalization_telescoping (x : Int) (m : Nat) :
    4 * x + scaledPadNormSq x m = (m : Int) + 4 * pow2Iter x m := by
  induction m with
  | zero =>
    simp [scaledPadNormSq, pow2Iter]
  | succ k ih =>
    simp only [scaledPadNormSq, pow2Iter]
    have hstep := alsh_telescoping_step (pow2Iter x k)
    have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hcast]
    omega

/-- Theorem 4: Exponential contraction of the residual term `||k||^(2^(m+1))` when `||k|| < 1`.
    Cleared of denominator `b > 0`: for `0 < a < b`, squaring strictly contracts (`a * a < a * b`). -/
theorem alsh_residual_strict_contraction (a b : Nat) (ha : 0 < a) (hlt : a < b) :
    a * a < a * b :=
  Nat.mul_lt_mul_of_pos_left hlt ha

/-- Theorem 5: Equalized-norm MIPS-to-L2 distance monotonicity.
    When `||P(k1)||^2 = ||P(k2)||^2 = C` and `<q, k1> > <q, k2>`, the L2 squared distance
    `C + Q2 - 2 * <q, k1>` is strictly smaller than `C + Q2 - 2 * <q, k2>`. -/
theorem alsh_l2_distance_mips_monotonicity (C Q2 ip1 ip2 : Int) (h_ip : ip2 < ip1) :
    C + Q2 - 2 * ip1 < C + Q2 - 2 * ip2 := by
  omega

/-- Theorem 6: Constructive proof that naive Cosine LSH fails MIPS on varying-norm keys.
    With query `q = (1, 0)`, high-norm key `k_hi = (3, 4)` (`||k_hi|| = 5`, `<q, k_hi> = 3`),
    and low-norm aligned key `k_lo = (1, 0)` (`||k_lo|| = 1`, `<q, k_lo> = 1`):
    `k_hi` strictly wins MIPS (`3 > 1`) while `k_lo` strictly wins squared cosine (`1/1 > 9/25`). -/
theorem cosine_lsh_fails_mips_counterexample :
    let ip_hi : Int := dotList [1, 0] [3, 4]
    let ip_lo : Int := dotList [1, 0] [1, 0]
    let n2_hi : Int := dotList [3, 4] [3, 4]
    let n2_lo : Int := dotList [1, 0] [1, 0]
    ip_lo < ip_hi ∧ ip_hi * ip_hi * n2_lo < ip_lo * ip_lo * n2_hi := by
  decide

/-! ### 2. SimHash Hamming Distance & Multi-Table LSH Amplification -/

/-- Hamming distance between two SimHash bit-signatures. -/
def hamming : List Bool → List Bool → Nat
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => (if a == b then 0 else 1) + hamming as bs

/-- Theorem 7: SimHash Hamming distance is symmetric. -/
theorem hamming_symmetric (a b : List Bool) :
    hamming a b = hamming b a := by
  induction a generalizing b with
  | nil =>
    cases b <;> rfl
  | cons x xs ih =>
    cases b with
    | nil => rfl
    | cons y ys =>
      simp only [hamming, ih ys]
      cases x <;> cases y <;> rfl

/-- Theorem 8: Identical SimHash signatures have zero Hamming distance. -/
theorem hamming_self_zero (a : List Bool) :
    hamming a a = 0 := by
  induction a with
  | nil => rfl
  | cons x xs ih =>
    cases x <;> simp [hamming, ih]

/-- Theorem 9: Monotonicity of `k`-bit AND-signature collision probability (`p1 ≤ p2 → p1^k ≤ p2^k`). -/
theorem lsh_and_signature_monotone (p1 p2 k : Nat) (h : p1 ≤ p2) :
    p1 ^ k ≤ p2 ^ k := by
  induction k with
  | zero => exact Nat.le_refl 1
  | succ n ih =>
    rw [Nat.pow_succ, Nat.pow_succ]
    exact Nat.mul_le_mul ih h

/-- Theorem 10: Multi-table OR-amplification monotonicity (`1 - (1 - q)^L` increases with `L`).
    Cleared of denominator `D` (with miss numerator `m = D - q ≤ D`):
    adding a hash table shrinks miss probability `(m^(L+1) / D^(L+1) ≤ m^L / D^L)`,
    i.e., `m^(L + 1) ≤ D * m^L`. -/
theorem lsh_multitable_or_amplification_monotone (m D L : Nat) (hm : m ≤ D) :
    m ^ (L + 1) ≤ D * m ^ L := by
  rw [Nat.pow_succ, Nat.mul_comm (m ^ L) m]
  exact Nat.mul_le_mul_right (m ^ L) hm

end ALSHMips
