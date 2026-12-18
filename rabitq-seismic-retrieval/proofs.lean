/-
Machine-checked formal proofs (pure Lean 4 core, zero external dependencies,
zero `sorry`, zero custom axioms) for `rabitq-seismic-retrieval`:

1. `ar_rabitq_bit_budget_general` & `ar_rabitq_768_beats_2bit_budget`:
   Bit-budget dominance of AR-RaBitQ (r principal dims at b_hi bits + (D-r)
   orthogonal complement dims at 1 bit) vs. uniform B-bit RaBitQ.
2. `fastscan_uint16_no_overflow`:
   Proves AVX-512 uint16 FastScan LUT accumulation cannot overflow for any
   dimension D <= 1024 (M = D/4 <= 256 nibbles, LUT entries <= 255).
3. `centroid_residual_ip_decomposition_exact`:
   Exact algebraic identity <x, q> = <c, q> + <o, c> + <o, q_r> for o = x - c,
   q_r = q - c over finite-dimensional integer vectors.
4. `ar_rabitq_orthogonal_split_exact`:
   Exact inner-product split <o_par + o_perp, q_par + q_perp> = <o_par, q_par> + <o_perp, q_perp>
   under orthogonality <o_par, q_perp> = 0 and <o_perp, q_par> = 0.
5. `hybrid_upper_bound_pruning_soundness`:
   Soundness of Certified Joint Seismic-RaBitQ Hybrid pruning: when sparse and
   dense upper bounds hold and joint UB < theta, the true hybrid score < theta.
-/

namespace RabitqSeismicProofs

/-! ### 1. AR-RaBitQ Bit-Budget & Nibble-Alignment Theorems -/

/-- General bit-budget bound for AR-RaBitQ vs. uniform B-bit RaBitQ. -/
theorem ar_rabitq_bit_budget_general
    (D r b_hi B : Nat)
    (hr : r ≤ D)
    (hb : 1 ≤ b_hi)
    (hB : 1 ≤ B)
    (halloc : r * (b_hi - 1) ≤ (B - 1) * D) :
    r * b_hi + (D - r) ≤ B * D := by
  cases b_hi with
  | zero => omega
  | succ b' =>
      cases B with
      | zero => omega
      | succ B' =>
          simp only [Nat.add_sub_cancel] at halloc
          have h1 : r * (b' + 1) = r * b' + r := by
            rw [Nat.mul_add, Nat.mul_one]
          have h2 : (B' + 1) * D = B' * D + D := by
            rw [Nat.add_mul, Nat.one_mul]
          omega

/-- Concrete D=768, r=108, b_hi=8 AR-RaBitQ uses strictly fewer bits than 2-bit RaBitQ
    and keeps complement dimension D-r = 660 divisible by 4 (FastScan nibble-aligned). -/
theorem ar_rabitq_768_beats_2bit_budget :
    108 * 8 + (768 - 108) < 2 * 768 ∧ (768 - 108) % 4 = 0 := by
  omega

/-! ### 2. AVX-512 FastScan uint16 Accumulator Non-Overflow Theorem -/

/-- For any M <= 256 nibbles (D <= 1024) and uint8 LUT entries <= 255,
    the accumulated sum is strictly below 2^16 = 65536 (zero uint16 overflow). -/
theorem fastscan_uint16_no_overflow (M : Nat) (hM : M ≤ 256) :
    M * 255 < 65536 := by
  omega

/-- Concrete D=768 (M=192 nibbles): max uint16 sum is 48960 < 65536. -/
theorem fastscan_768_uint16_no_overflow :
    (768 / 4) * 255 = 48960 ∧ 48960 < 65536 := by
  omega

/-! ### 3. Exact Centroid-Residual Inner-Product Decomposition -/

def dot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dot xs ys

def vecSub : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x - y) :: vecSub xs ys

def vecAdd : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x + y) :: vecAdd xs ys

/-- Exact algebraic identity: <x, q> = <c, q> + <x - c, c> + <x - c, q - c>. -/
theorem centroid_residual_ip_decomposition_exact :
    ∀ (x q c : List Int),
      x.length = q.length →
      q.length = c.length →
      dot x q = dot c q + dot (vecSub x c) c + dot (vecSub x c) (vecSub q c)
  | [], [], [], _, _ => by
      simp [dot, vecSub]
  | a :: xs, b :: qs, m :: cs, h1, h2 => by
      simp only [List.length_cons, Nat.succ.injEq] at h1 h2
      have ih := centroid_residual_ip_decomposition_exact xs qs cs h1 h2
      simp only [dot, vecSub]
      have hcoord : a * b = m * b + (a - m) * m + (a - m) * (b - m) := by
        have hsub1 : (a - m) * m = a * m - m * m := Int.sub_mul a m m
        have hsub2 : (a - m) * (b - m) = a * b - a * m - m * b + m * m := by
          rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
          omega
        omega
      omega

/-! ### 4. AR-RaBitQ Exact Orthogonal Subspace Inner-Product Split -/

theorem dot_add_left :
    ∀ (u v w : List Int),
      u.length = v.length →
      v.length = w.length →
      dot (vecAdd u v) w = dot u w + dot v w
  | [], [], [], _, _ => by simp [dot, vecAdd]
  | a :: us, b :: vs, c :: ws, h1, h2 => by
      simp only [List.length_cons, Nat.succ.injEq] at h1 h2
      have ih := dot_add_left us vs ws h1 h2
      simp only [dot, vecAdd]
      have hcoord : (a + b) * c = a * c + b * c := Int.add_mul a b c
      omega

theorem dot_add_right :
    ∀ (u v w : List Int),
      u.length = v.length →
      v.length = w.length →
      dot u (vecAdd v w) = dot u v + dot u w
  | [], [], [], _, _ => by simp [dot]
  | a :: us, b :: vs, c :: ws, h1, h2 => by
      simp only [List.length_cons, Nat.succ.injEq] at h1 h2
      have ih := dot_add_right us vs ws h1 h2
      simp only [dot, vecAdd]
      have hcoord : a * (b + c) = a * b + a * c := Int.mul_add a b c
      omega

/-- Under orthogonality <o_par, q_perp> = 0 and <o_perp, q_par> = 0,
    <o_par + o_perp, q_par + q_perp> = <o_par, q_par> + <o_perp, q_perp>. -/
theorem ar_rabitq_orthogonal_split_exact
    (o_par o_perp q_par q_perp : List Int)
    (hl1 : o_par.length = o_perp.length)
    (hl2 : o_perp.length = q_par.length)
    (hl3 : q_par.length = q_perp.length)
    (horth1 : dot o_par q_perp = 0)
    (horth2 : dot o_perp q_par = 0) :
    dot (vecAdd o_par o_perp) (vecAdd q_par q_perp) =
      dot o_par q_par + dot o_perp q_perp := by
  have hlen_add : (vecAdd q_par q_perp).length = q_par.length := by
    clear horth1 horth2 hl1 hl2
    induction q_par generalizing q_perp with
    | nil =>
        cases q_perp with
        | nil => rfl
        | cons _ _ => simp at hl3
    | cons a as ih =>
        cases q_perp with
        | nil => simp at hl3
        | cons b bs =>
            simp only [List.length_cons, Nat.succ.injEq] at hl3
            simp [vecAdd, ih bs hl3]
  have hleft := dot_add_left o_par o_perp (vecAdd q_par q_perp) hl1 (by omega)
  have hr1 := dot_add_right o_par q_par q_perp (by omega) hl3
  have hr2 := dot_add_right o_perp q_par q_perp hl2 hl3
  omega

/-! ### 5. Certified Joint Seismic-RaBitQ Hybrid Pruning Soundness -/

/-- If s_sparse <= u_sparse and s_dense <= s_hat + eps (certified RaBitQ event),
    then for any non-negative weights lambda_s, lambda_d >= 0,
    when the joint upper bound is < theta, the true hybrid score is strictly < theta
    (zero false pruning of any document with true score >= theta). -/
theorem hybrid_upper_bound_pruning_soundness
    (lambda_s lambda_d s_sparse u_sparse s_dense s_hat eps theta : Int)
    (hls : 0 ≤ lambda_s)
    (hld : 0 ≤ lambda_d)
    (hsp : s_sparse ≤ u_sparse)
    (hdn : s_dense ≤ s_hat + eps)
    (hprune : lambda_s * u_sparse + lambda_d * (s_hat + eps) < theta) :
    lambda_s * s_sparse + lambda_d * s_dense < theta := by
  have h1 : lambda_s * s_sparse ≤ lambda_s * u_sparse :=
    Int.mul_le_mul_of_nonneg_left hsp hls
  have h2 : lambda_d * s_dense ≤ lambda_d * (s_hat + eps) :=
    Int.mul_le_mul_of_nonneg_left hdn hld
  omega

end RabitqSeismicProofs
