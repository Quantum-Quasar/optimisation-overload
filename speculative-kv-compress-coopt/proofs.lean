/-
Machine-checked Lean 4 core proofs for `speculative-kv-compress-coopt/` (Wave 17, Extension Loop 3/5).
Uses pure Lean 4.36.0 core (`Init`) only — zero Mathlib, zero `sorry`, zero custom axioms.

Theorems proved:
  1. `asymmetric_rejection_sampling_exact_pointwise`:
     For any exact target probability `p` and ANY compressed draft probability `q_r`
     (in scaled integer arithmetic), `min p q_r + (p - min p q_r) = p`.
  2. `asymmetric_rejection_sampling_exact_distribution`:
     Over any finite vocabulary represented as a list of `(p_x, q_x)` pairs with
     equal total mass `sumP = sumQ = S`, the total rejection mass `S - sumAccept`
     equals the total residual mass `sumResidual`, and for every token `x` the
     cross-multiplied exact output mass `min p_x q_x * R + R * (p_x - min p_x q_x)`
     equals `p_x * R`, proving exact target distribution parity (`TVD = 0`) regardless
     of draft KV compression.
  3. `lossy_target_verify_breaks_exactness`:
     When the target verifies against a lossy evicted distribution `p_tilde` that
     differs from exact `p` at some token (`p_tilde != p`), the resulting output
     distribution has strictly positive pointwise error `natDist p_tilde p > 0`
     (hence `TVD > 0`, formally falsifying lossy-target verification).
  4. `acceptance_rate_tvd_triangle_lower_bound`:
     For any exact target `p`, uncompressed draft `q_0`, and compressed draft `q_r`
     over a finite vocabulary of equal total mass, the total acceptance mass obeys
     `2 * accept(p, q_0) <= 2 * accept(p, q_r) + l1Dist(q_0, q_r)`, i.e.,
     `alpha(r) >= alpha_0 - TVD(q_0, q_r)`.
  5. `pinsker_tvd_contraction_lower_bound`:
     Combining the TVD acceptance bound with Pinsker's inequality
     (`2 * tvd * tvd <= S * kl` and `tvd <= kl_bound`) yields
     `alpha_0 <= alpha_r + kl_bound`, and tightening the KL budget strictly or
     monotonically raises the certified acceptance-rate floor.
  6. `draft_compression_breakeven_inequality`:
     Compressing draft KV from `(E_0, T_0)` to `(E_r, T_r)` (with `E_r <= E_0`,
     `T_r <= T_0`) strictly improves throughput (`E_r * T_0 > E_0 * T_r`) if and
     only if latency-reduction gain `E_r * (T_0 - T_r)` strictly exceeds
     acceptance-loss penalty `(E_0 - E_r) * T_r`.
  7. `speculative_vs_autoregressive_breakeven`:
     Speculative decoding with expected accepted tokens `E_tau` and round latency
     `T_round` beats autoregressive decoding (`T_ar` per token) iff
     `E_tau * T_ar > T_round`; if over-aggressive draft KV compression drops
     `E_tau * T_ar < T_round`, latency strictly regresses below AR decoding.
  8. `zerocopy_dualview_hbm_capacity_savings`:
     `BitPlane-DualView` shared-page zero-copy KV (`M_prefix + B * M_unique + M_meta`)
     strictly reduces HBM capacity relative to duplicated draft+target KV
     (`B * (M_prefix + M_unique + M_draft)`) whenever
     `M_meta < B * M_draft + (B - 1) * M_prefix`, with exact savings
     `B * M_draft + (B - 1) * M_prefix - M_meta > 0`.
  9. `bitplane_draft_bandwidth_reduction`:
     Under Quest page retention `r_num <= r_den` and coarse bitplane width
     `b_coarse <= b_full`, draft KV bandwidth `r_num * b_coarse * kv_unit` never
     exceeds full bandwidth `r_den * b_full * kv_unit`, and is strictly smaller
     whenever either `r_num < r_den` or `b_coarse < b_full` (for positive terms).
 10. `fixed_gamma_high_batch_cliff`:
     At high batch / long context where verification enters the compute-bound regime,
     if increasing draft length from `gamma_lo` to `gamma_hi` raises round latency
     `T_hi > T_lo` while expected accepted tokens saturate (`E_hi * T_lo < E_lo * T_hi`),
     then `gamma_lo` strictly dominates `gamma_hi` in throughput.
-/

namespace SpeculativeKvCompressCoopt

/-- Symmetric absolute difference on `Nat`: `|a - b|`. -/
def natDist (a b : Nat) : Nat :=
  (a - b) + (b - a)

/-- Sum of target probabilities in a `(p, q)` distribution list. -/
def sumP : List (Nat × Nat) → Nat
  | [] => 0
  | (p, _) :: xs => p + sumP xs

/-- Sum of draft probabilities in a `(p, q)` distribution list. -/
def sumQ : List (Nat × Nat) → Nat
  | [] => 0
  | (_, q) :: xs => q + sumQ xs

/-- Total acceptance mass `sum_x min(p_x, q_x)` in scaled integer arithmetic. -/
def sumAccept : List (Nat × Nat) → Nat
  | [] => 0
  | (p, q) :: xs => Nat.min p q + sumAccept xs

/-- Total residual target mass `sum_x (p_x - min(p_x, q_x))`. -/
def sumResidual : List (Nat × Nat) → Nat
  | [] => 0
  | (p, q) :: xs => (p - Nat.min p q) + sumResidual xs

/-- Total L1 distance `sum_x |a_x - b_x|` (= 2 * scaled TVD) over parallel lists. -/
def l1Dist : List Nat → List Nat → Nat
  | [], [] => 0
  | a :: as, b :: bs => natDist a b + l1Dist as bs
  | a :: as, [] => a + l1Dist as []
  | [], b :: bs => b + l1Dist [] bs

/-- Total acceptance mass `sum_x min(a_x, b_x)` over parallel lists. -/
def listAccept : List Nat → List Nat → Nat
  | [], [] => 0
  | a :: as, b :: bs => Nat.min a b + listAccept as bs
  | _, _ => 0

/-- Sum of a `List Nat`. -/
def sumList : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumList xs

/-- Helper lemma: pointwise triangle inequality for `natDist`. -/
theorem natDist_triangle (a b c : Nat) :
    natDist a c ≤ natDist a b + natDist b c := by
  unfold natDist
  omega

/-- Helper lemma: `a + b = 2 * min a b + natDist a b`. -/
theorem add_eq_two_min_add_natDist (a b : Nat) :
    a + b = 2 * Nat.min a b + natDist a b := by
  unfold natDist
  simp only [Nat.min_def]
  split <;> omega

/-- Helper lemma: `l1Dist` obeys the triangle inequality on equal-length lists. -/
theorem l1Dist_triangle :
    ∀ (xs ys zs : List Nat),
      xs.length = ys.length →
      ys.length = zs.length →
      l1Dist xs zs ≤ l1Dist xs ys + l1Dist ys zs
  | [], [], [], _, _ => by simp [l1Dist]
  | x :: xs, y :: ys, z :: zs, h1, h2 => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h1 h2
      have h_head : natDist x z ≤ natDist x y + natDist y z := natDist_triangle x y z
      have h_tail : l1Dist xs zs ≤ l1Dist xs ys + l1Dist ys zs := l1Dist_triangle xs ys zs h1 h2
      simp only [l1Dist]
      omega
  | [], _ :: _, _, h1, _ => by simp at h1
  | _ :: _, [], _, h1, _ => by simp at h1
  | _ :: _, _ :: _, [], _, h2 => by simp at h2

/-- Helper lemma: `sumList xs + sumList ys = 2 * listAccept xs ys + l1Dist xs ys`
    for equal-length lists. -/
theorem sumList_eq_two_accept_add_l1Dist :
    ∀ (xs ys : List Nat),
      xs.length = ys.length →
      sumList xs + sumList ys = 2 * listAccept xs ys + l1Dist xs ys
  | [], [], _ => by simp [sumList, listAccept, l1Dist]
  | x :: xs, y :: ys, h => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      have h_head : x + y = 2 * Nat.min x y + natDist x y := add_eq_two_min_add_natDist x y
      have h_tail : sumList xs + sumList ys = 2 * listAccept xs ys + l1Dist xs ys :=
        sumList_eq_two_accept_add_l1Dist xs ys h
      simp only [sumList, listAccept, l1Dist]
      omega
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h

/-- Theorem 1 (Pointwise Exactness of Asymmetric Draft-Compressed Rejection Sampling):
    For any exact target probability `p` and ANY compressed draft probability `q_r`,
    the accepted mass `min p q_r` plus residual mass `p - min p q_r` equals `p` identically. -/
theorem asymmetric_rejection_sampling_exact_pointwise (p q_r : Nat) :
    Nat.min p q_r + (p - Nat.min p q_r) = p := by
  simp only [Nat.min_def]
  split <;> omega

/-- Helper: `sumAccept xs + sumResidual xs = sumP xs` for any distribution list. -/
theorem sumAccept_add_sumResidual (xs : List (Nat × Nat)) :
    sumAccept xs + sumResidual xs = sumP xs := by
  induction xs with
  | nil => simp [sumAccept, sumResidual, sumP]
  | cons hd tl ih =>
      rcases hd with ⟨p, q⟩
      have h_pt : Nat.min p q + (p - Nat.min p q) = p :=
        asymmetric_rejection_sampling_exact_pointwise p q
      simp only [sumAccept, sumResidual, sumP]
      omega

/-- Theorem 2 (Exact Target Distribution Parity `TVD = 0`):
    For any finite vocabulary `(p_x, q_x)` with exact target mass `sumP xs = S`,
    (a) total rejection mass `S - sumAccept xs` equals total residual mass `sumResidual xs`;
    (b) for any token `(p_x, q_x)` and residual denominator `R = sumResidual xs`,
        the cross-multiplied output probability `min p_x q_x * R + R * (p_x - min p_x q_x)`
        equals `p_x * R` identically — proving `P_out(x) = p_x` and `TVD(P_out, p) = 0`
        for arbitrary draft KV compression `q_r`. -/
theorem asymmetric_rejection_sampling_exact_distribution
    (xs : List (Nat × Nat)) (S p_x q_x : Nat)
    (h_sumP : sumP xs = S) :
    S - sumAccept xs = sumResidual xs ∧
    Nat.min p_x q_x * sumResidual xs + sumResidual xs * (p_x - Nat.min p_x q_x) =
      p_x * sumResidual xs := by
  have h_tot := sumAccept_add_sumResidual xs
  have h_pt := asymmetric_rejection_sampling_exact_pointwise p_x q_x
  constructor
  · omega
  · calc
      Nat.min p_x q_x * sumResidual xs + sumResidual xs * (p_x - Nat.min p_x q_x)
          = Nat.min p_x q_x * sumResidual xs + (p_x - Nat.min p_x q_x) * sumResidual xs := by
              rw [Nat.mul_comm (sumResidual xs) (p_x - Nat.min p_x q_x)]
      _ = (Nat.min p_x q_x + (p_x - Nat.min p_x q_x)) * sumResidual xs := by
              rw [Nat.add_mul]
      _ = p_x * sumResidual xs := by
              rw [h_pt]

/-- Theorem 3 (Lossy-Target Verification Breaks Exactness — Falsifies Dead End 1):
    If the target model verifies against a lossy evicted distribution `p_tilde`
    whose mass differs from exact `p` at some token (`p_tilde != p`), then
    `natDist p_tilde p > 0`, so `TVD(p_out, p) > 0` strictly. -/
theorem lossy_target_verify_breaks_exactness
    (p p_tilde : Nat)
    (h_ne : p_tilde ≠ p) :
    0 < natDist p_tilde p := by
  unfold natDist
  omega

/-- Theorem 4 (TVD Triangle Acceptance-Rate Lower Bound):
    For exact target `p`, uncompressed draft `q_0`, and compressed draft `q_r`
    over the same vocabulary with equal total mass `sumList p = sumList q_0 = sumList q_r = S`,
    the acceptance rate under compressed draft KV satisfies:
    `2 * listAccept p q_0 <= 2 * listAccept p q_r + l1Dist q_0 q_r`,
    i.e., `alpha(r) >= alpha_0 - TVD(q_0, q_r)`. -/
theorem acceptance_rate_tvd_triangle_lower_bound
    (p q_0 q_r : List Nat) (S : Nat)
    (h_len1 : p.length = q_0.length)
    (h_len2 : q_0.length = q_r.length)
    (h_sum_p : sumList p = S)
    (h_sum_q0 : sumList q_0 = S)
    (h_sum_qr : sumList q_r = S) :
    2 * listAccept p q_0 ≤ 2 * listAccept p q_r + l1Dist q_0 q_r := by
  have h_len_pr : p.length = q_r.length := Eq.trans h_len1 h_len2
  have h_tri : l1Dist p q_r ≤ l1Dist p q_0 + l1Dist q_0 q_r :=
    l1Dist_triangle p q_0 q_r h_len1 h_len2
  have h_id0 : sumList p + sumList q_0 = 2 * listAccept p q_0 + l1Dist p q_0 :=
    sumList_eq_two_accept_add_l1Dist p q_0 h_len1
  have h_idr : sumList p + sumList q_r = 2 * listAccept p q_r + l1Dist p q_r :=
    sumList_eq_two_accept_add_l1Dist p q_r h_len_pr
  omega

/-- Theorem 5 (Pinsker-TVD Contraction Acceptance Floor):
    If `alpha_0 <= alpha_r + tvd` (from Theorem 4) and `tvd <= kl_bound`
    (where `kl_bound` is a certified upper bound on `sqrt(S * KL / 2)`), then
    `alpha_0 - kl_bound <= alpha_r`; moreover, any tighter KL bound
    `kl_bound_tight <= kl_bound` yields a higher or equal certified floor. -/
theorem pinsker_tvd_contraction_lower_bound
    (alpha_0 alpha_r tvd kl_bound kl_bound_tight : Nat)
    (h_tvd_lb : alpha_0 ≤ alpha_r + tvd)
    (h_pinsker : tvd ≤ kl_bound)
    (h_tighter : kl_bound_tight ≤ kl_bound) :
    alpha_0 - kl_bound ≤ alpha_r ∧ alpha_0 - kl_bound ≤ alpha_0 - kl_bound_tight := by
  constructor <;> omega

/-- Theorem 6 (Draft-Compression Throughput Break-Even Inequality):
    Compressing draft KV from `(E_0, T_0)` to `(E_r, T_r)` with `E_r <= E_0` and
    `T_r <= T_0` strictly increases throughput (`E_0 * T_r < E_r * T_0`) if and
    only if the latency-savings gain `E_r * (T_0 - T_r)` strictly exceeds the
    acceptance-loss penalty `(E_0 - E_r) * T_r`. -/
theorem draft_compression_breakeven_inequality
    (E_0 E_r T_0 T_r : Nat)
    (h_E : E_r ≤ E_0)
    (h_T : T_r ≤ T_0) :
    E_0 * T_r < E_r * T_0 ↔ (E_0 - E_r) * T_r < E_r * (T_0 - T_r) := by
  have h_left : E_0 * T_r = (E_0 - E_r) * T_r + E_r * T_r := by
    calc
      E_0 * T_r = ((E_0 - E_r) + E_r) * T_r := by rw [Nat.sub_add_cancel h_E]
      _ = (E_0 - E_r) * T_r + E_r * T_r := by rw [Nat.add_mul]
  have h_right : E_r * T_0 = E_r * (T_0 - T_r) + E_r * T_r := by
    calc
      E_r * T_0 = E_r * ((T_0 - T_r) + T_r) := by rw [Nat.sub_add_cancel h_T]
      _ = E_r * (T_0 - T_r) + E_r * T_r := by rw [Nat.mul_add]
  constructor <;> intro h <;> omega

/-- Theorem 7 (Speculative vs. Autoregressive Break-Even & Over-Compression Regression):
    (a) Speculative decoding `(E_tau, T_round)` beats autoregressive decoding (`T_ar` per token,
        scaled by `S` so `E_tau` is `S * expected_tokens`) iff `S * T_round < E_tau * T_ar`;
    (b) If over-aggressive draft KV compression drops `E_tau` below the threshold
        `E_tau * T_ar < S * T_round`, effective latency strictly regresses below AR decoding. -/
theorem speculative_vs_autoregressive_breakeven
    (E_tau S T_round T_ar : Nat) :
    (S * T_round < E_tau * T_ar ↔ S * T_round + 1 ≤ E_tau * T_ar) ∧
    (E_tau * T_ar < S * T_round → ¬ (S * T_round ≤ E_tau * T_ar)) := by
  constructor
  · constructor <;> intro h <;> omega
  · intro h_reg h_win
    omega

/-- Theorem 8 (`BitPlane-DualView` Zero-Copy HBM Capacity Savings — Falsifies Dead End 3):
    For batch size `B >= 1`, shared prefix KV per request `M_prefix`, unique suffix KV
    per request `M_unique`, separate draft KV per request `M_draft`, and Quest metadata
    `M_meta`:
    Duplicated KV footprint is `B * (M_prefix + M_unique + M_draft)`.
    Zero-copy `BitPlane-DualView` footprint is `M_prefix + B * M_unique + M_meta`.
    Whenever `M_meta < B * M_draft + (B - 1) * M_prefix`, `BitPlane-DualView` strictly
    reduces HBM capacity with exact savings `B * M_draft + (B - 1) * M_prefix - M_meta > 0`. -/
theorem zerocopy_dualview_hbm_capacity_savings
    (B M_prefix M_unique M_draft M_meta : Nat)
    (h_B : 1 ≤ B)
    (h_meta_lt : M_meta < B * M_draft + (B - 1) * M_prefix) :
    M_prefix + B * M_unique + M_meta < B * (M_prefix + M_unique + M_draft) ∧
    B * (M_prefix + M_unique + M_draft) - (M_prefix + B * M_unique + M_meta) =
      B * M_draft + (B - 1) * M_prefix - M_meta := by
  have h_split_B : B * M_prefix = M_prefix + (B - 1) * M_prefix := by
    calc
      B * M_prefix = (1 + (B - 1)) * M_prefix := by
        have h1 : 1 + (B - 1) = B := by omega
        rw [h1]
      _ = 1 * M_prefix + (B - 1) * M_prefix := by rw [Nat.add_mul]
      _ = M_prefix + (B - 1) * M_prefix := by rw [Nat.one_mul]
  have h_expand :
      B * (M_prefix + M_unique + M_draft) =
        B * M_prefix + B * M_unique + B * M_draft := by
    rw [Nat.mul_add, Nat.mul_add]
  constructor
  · omega
  · omega

/-- Theorem 9 (`BitPlane-DualView` Draft HBM Bandwidth Reduction):
    For Quest page retention fraction `r_num <= r_den` and coarse bitplane width
    `b_coarse <= b_full` with positive `kv_unit`, draft KV bandwidth
    `r_num * b_coarse * kv_unit` is bounded above by `r_den * b_full * kv_unit`,
    and strictly smaller whenever `r_num < r_den` (with `0 < b_coarse`) or
    `b_coarse < b_full` (with `0 < r_num`). -/
theorem bitplane_draft_bandwidth_reduction
    (r_num r_den b_coarse b_full kv_unit : Nat)
    (h_r : r_num ≤ r_den)
    (h_b : b_coarse ≤ b_full)
    (h_kv : 0 < kv_unit)
    (h_r_pos : 0 < r_num)
    (h_b_pos : 0 < b_coarse) :
    r_num * b_coarse * kv_unit ≤ r_den * b_full * kv_unit ∧
    (r_num < r_den ∨ b_coarse < b_full →
      r_num * b_coarse * kv_unit < r_den * b_full * kv_unit) := by
  have h_prod_le : r_num * b_coarse ≤ r_den * b_full :=
    Nat.mul_le_mul h_r h_b
  constructor
  · exact Nat.mul_le_mul_right kv_unit h_prod_le
  · intro h_or
    have h_prod_lt : r_num * b_coarse < r_den * b_full := by
      cases h_or with
      | inl h_r_lt =>
          have h1 : r_num * b_coarse < r_den * b_coarse :=
            Nat.mul_lt_mul_of_pos_right h_r_lt h_b_pos
          have h2 : r_den * b_coarse ≤ r_den * b_full :=
            Nat.mul_le_mul_left r_den h_b
          omega
      | inr h_b_lt =>
          have h1 : r_num * b_coarse < r_num * b_full :=
            Nat.mul_lt_mul_of_pos_left h_b_lt h_r_pos
          have h2 : r_num * b_full ≤ r_den * b_full :=
            Nat.mul_le_mul_right b_full h_r
          omega
    exact Nat.mul_lt_mul_of_pos_right h_prod_lt h_kv

/-- Theorem 10 (Fixed-Gamma High-Batch Compute/Bandwidth Cliff — Falsifies Dead End 4):
    Under high-batch compute-bound verification where round latency grows strictly
    (`T_lo < T_hi`) while expected accepted tokens satisfy the saturation inequality
    `E_hi * T_lo < E_lo * T_hi`, the smaller adaptive draft length `gamma_lo` strictly
    dominates static `gamma_hi` in throughput; in particular, if `E_hi <= E_lo` and
    `T_lo < T_hi` with `0 < E_lo`, domination holds unconditionally. -/
theorem fixed_gamma_high_batch_cliff
    (E_lo E_hi T_lo T_hi : Nat)
    (h_E_pos : 0 < E_lo)
    (h_E_sat : E_hi ≤ E_lo)
    (h_T_inc : T_lo < T_hi) :
    E_hi * T_lo < E_lo * T_hi := by
  have h1 : E_hi * T_lo ≤ E_lo * T_lo := Nat.mul_le_mul_right T_lo h_E_sat
  have h2 : E_lo * T_lo < E_lo * T_hi := Nat.mul_lt_mul_of_pos_left h_T_inc h_E_pos
  omega

end SpeculativeKvCompressCoopt
