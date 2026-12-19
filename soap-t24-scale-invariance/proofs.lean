/-
  Machine-Checked Lean 4 Proofs for Scale-Invariant Second-Order + 2:4 Sparse Co-Design
  (SupportLock-SOAP-T24: AdaFreq-SOAP x DD-T24 at 70B+ Scale)

  Pure Lean 4 core (Init only — ZERO import Mathlib, ZERO sorry, ZERO custom axioms).
  Verified via: $HOME/.elan/bin/lean soap-t24-scale-invariance/proofs.lean
-/

namespace SoapT24Proofs

/-- Theorem 1: Joint 2:4 + SOAP wall-clock composition strictly beats Dense AdamW.
    If SOAP reduces steps to target from k0 to ks (0 < ks <= k0) and 2:4 sparse GEMMs
    plus amortized refresh/repack overhead satisfy ts + ovh < t0, then total joint
    wall-clock time ks * (ts + ovh) is strictly less than dense AdamW time k0 * t0. -/
theorem joint_composition_beats_dense
    (ks k0 ts ovh t0 : Nat)
    (hks_pos : 0 < ks)
    (hk_le : ks ≤ k0)
    (ht_lt : ts + ovh < t0) :
    ks * (ts + ovh) < k0 * t0 := by
  have h1 : ks * (ts + ovh) < ks * t0 := Nat.mul_lt_mul_of_pos_left ht_lt hks_pos
  have h2 : ks * t0 ≤ k0 * t0 := Nat.mul_le_mul_right t0 hk_le
  exact Nat.lt_of_lt_of_le h1 h2

/-- Theorem 2: Joint 2:4 + SOAP strictly beats BOTH Dense SOAP and Sparse 2:4 AdamW.
    - Beats Dense SOAP (ks * t0) whenever ts + ovh < t0.
    - Beats Sparse 2:4 AdamW (k0 * ts) whenever overhead slack holds:
      ks * ovh < (k0 - ks) * ts (with ks < k0). -/
theorem joint_composition_beats_both_components
    (ks k0 ts ovh t0 : Nat)
    (hks_pos : 0 < ks)
    (hk_lt : ks < k0)
    (ht_lt : ts + ovh < t0)
    (h_slack : ks * ovh < (k0 - ks) * ts) :
    ks * (ts + ovh) < ks * t0 ∧ ks * (ts + ovh) < k0 * ts := by
  constructor
  · exact Nat.mul_lt_mul_of_pos_left ht_lt hks_pos
  · have h_expand : ks * (ts + ovh) = ks * ts + ks * ovh := Nat.mul_add ks ts ovh
    have h_split : k0 * ts = ks * ts + (k0 - ks) * ts := by
      calc k0 * ts
          = (ks + (k0 - ks)) * ts := by rw [Nat.add_sub_of_le (Nat.le_of_lt hk_lt)]
        _ = ks * ts + (k0 - ks) * ts := Nat.add_mul ks (k0 - ks) ts
    rw [h_expand, h_split]
    exact Nat.add_lt_add_left h_slack (ks * ts)

/-- Theorem 3: Exact DD-T24 curriculum wall-clock speedup inequality.
    With dense warmup fraction w / d (w < d) and sparse step time ts < t0,
    the weighted curriculum step time w * t0 + (d - w) * ts is strictly less than
    pure dense time d * t0. -/
theorem dd_t24_curriculum_beats_dense
    (w d ts t0 : Nat)
    (hw_lt : w < d)
    (ht_lt : ts < t0) :
    w * t0 + (d - w) * ts < d * t0 := by
  have hdw_pos : 0 < d - w := Nat.sub_pos_of_lt hw_lt
  have h_sparse : (d - w) * ts < (d - w) * t0 := Nat.mul_lt_mul_of_pos_left ht_lt hdw_pos
  have h_sum : w * t0 + (d - w) * ts < w * t0 + (d - w) * t0 :=
    Nat.add_lt_add_left h_sparse (w * t0)
  have h_factor : w * t0 + (d - w) * t0 = d * t0 := by
    rw [← Nat.add_mul]
    rw [Nat.add_sub_of_le (Nat.le_of_lt hw_lt)]
  rw [h_factor] at h_sum
  exact h_sum

/-- Theorem 4: Blocked Kronecker memory scaling O(d * b) vs O(d^2).
    Splitting dimension d = k * b into k blocks of size b yields:
      (a) Exact identity: blocked memory k * b^2 = d * b,
      (b) Exact factor-k reduction: k * (k * b^2) = d^2, and
      (c) Strict memory savings: k * b^2 < d^2 for all k >= 2, b >= 1. -/
theorem blocked_kronecker_memory_scaling
    (k b : Nat)
    (hk : 2 ≤ k)
    (hb : 1 ≤ b) :
    k * (b * b) = (k * b) * b ∧
    k * (k * (b * b)) = (k * b) * (k * b) ∧
    k * (b * b) < (k * b) * (k * b) := by
  have h_db : k * (b * b) = (k * b) * b := (Nat.mul_assoc k b b).symm
  have h_factor : k * (k * (b * b)) = (k * b) * (k * b) := by
    calc k * (k * (b * b))
        = k * ((k * b) * b) := by rw [h_db]
      _ = k * (b * (k * b)) := by rw [Nat.mul_comm (k * b) b]
      _ = (k * b) * (k * b) := (Nat.mul_assoc k b (k * b)).symm
  have h_strict : k * (b * b) < (k * b) * (k * b) := by
    have hbb_pos : 0 < b * b := Nat.mul_pos hb hb
    have hkbb_pos : 0 < k * (b * b) := Nat.mul_pos (Nat.lt_of_lt_of_le (by decide : 0 < 2) hk) hbb_pos
    have h1_lt_k : 1 < k := Nat.lt_of_lt_of_le (by decide : 1 < 2) hk
    calc k * (b * b)
        = 1 * (k * (b * b)) := (Nat.one_mul _).symm
      _ < k * (k * (b * b)) := Nat.mul_lt_mul_of_pos_right h1_lt_k hkbb_pos
      _ = (k * b) * (k * b) := h_factor
  exact ⟨h_db, h_factor, h_strict⟩

/-- Theorem 5: Blocked Kronecker eigh FLOP scaling O(d * b^2) vs O(d^3).
    Splitting d = k * b reduces O(d^3) eigendecomposition work by an exact factor k^2:
      (k * k) * (k * (b * b * b)) = (k * b) * (k * b) * (k * b). -/
theorem blocked_kronecker_eigh_flop_scaling (k b : Nat) :
    (k * k) * (k * (b * b * b)) = (k * b) * (k * b) * (k * b) := by
  have h2 : k * (k * (b * b)) = (k * b) * (k * b) := by
    calc k * (k * (b * b))
        = k * ((k * b) * b) := by rw [← Nat.mul_assoc k b b]
      _ = k * (b * (k * b)) := by rw [Nat.mul_comm (k * b) b]
      _ = (k * b) * (k * b) := (Nat.mul_assoc k b (k * b)).symm
  calc (k * k) * (k * (b * b * b))
      = k * (k * (k * ((b * b) * b))) := Nat.mul_assoc k k _
    _ = k * (k * ((k * (b * b)) * b)) := by rw [← Nat.mul_assoc k (b * b) b]
    _ = k * ((k * (k * (b * b))) * b) := by rw [← Nat.mul_assoc k (k * (b * b)) b]
    _ = k * (((k * b) * (k * b)) * b) := by rw [h2]
    _ = k * (b * ((k * b) * (k * b))) := by rw [Nat.mul_comm ((k * b) * (k * b)) b]
    _ = (k * b) * ((k * b) * (k * b)) := (Nat.mul_assoc k b _).symm
    _ = (k * b) * (k * b) * (k * b) := (Nat.mul_assoc (k * b) (k * b) (k * b)).symm

/-- Theorem 6: Tikhonov floor positivity & non-singularity on masked 2:4 coordinates.
    Even when a 2:4 mask zeroes out a coordinate/subspace (lambda = 0), adding a strict
    Tikhonov floor eps > 0 guarantees lambda + eps >= eps > 0 (strictly non-singular). -/
theorem tikhonov_floor_positivity_on_masked_coord
    (lam eps : Nat)
    (heps : 0 < eps) :
    eps ≤ lam + eps ∧ 0 < lam + eps := by
  constructor
  · exact Nat.le_add_left eps lam
  · exact Nat.lt_of_lt_of_le heps (Nat.le_add_left eps lam)

/-- Theorem 7a: Tikhonov condition number cap on zeroed/rank-deficient 2:4 blocks.
    For any lam_min, lam_max, eps (including lam_min = 0 on zeroed 2:4 blocks):
      (lam_max + eps) / (lam_min + eps) <= (lam_max + eps) / eps
    (cleared of denominators: (lam_max + eps) * eps <= (lam_max + eps) * (lam_min + eps)). -/
theorem tikhonov_condition_number_cap
    (lam_min lam_max eps : Nat) :
    (lam_max + eps) * eps ≤ (lam_max + eps) * (lam_min + eps) := by
  exact Nat.mul_le_mul_left (lam_max + eps) (Nat.le_add_left eps lam_min)

/-- Theorem 7b: Strict condition number improvement under Tikhonov damping.
    Whenever lam_min < lam_max and eps > 0, damping strictly improves conditioning:
      (lam_max + eps) * lam_min < lam_max * (lam_min + eps). -/
theorem tikhonov_condition_number_strict_improvement
    (lam_min lam_max eps : Nat)
    (hlt : lam_min < lam_max)
    (heps : 0 < eps) :
    (lam_max + eps) * lam_min < lam_max * (lam_min + eps) := by
  have h1 : (lam_max + eps) * lam_min = lam_max * lam_min + eps * lam_min :=
    Nat.add_mul lam_max eps lam_min
  have h2 : lam_max * (lam_min + eps) = lam_max * lam_min + lam_max * eps :=
    Nat.mul_add lam_max lam_min eps
  have h3 : eps * lam_min = lam_min * eps := Nat.mul_comm eps lam_min
  have h4 : lam_min * eps < lam_max * eps := Nat.mul_lt_mul_of_pos_right hlt heps
  rw [h1, h2, h3]
  exact Nat.add_lt_add_left h4 (lam_max * lam_min)

/-- Theorem 8: Amortized eigen-refresh overhead ceiling.
    If AdaFreq-SOAP enforces minimum refresh interval t_min <= t_eff and single-refresh
    cost satisfies q * c_eigh <= p * t_min * c_step (i.e. overhead <= p / q at t_min),
    then the amortized overhead ceiling c_eigh / (t_eff * c_step) <= p / q holds for all
    effective refresh intervals t_eff >= t_min. -/
theorem amortized_eigen_refresh_overhead_ceiling
    (c_eigh c_step p q t_min t_eff : Nat)
    (h_base : q * c_eigh ≤ p * t_min * c_step)
    (h_ge : t_min ≤ t_eff) :
    q * c_eigh ≤ p * t_eff * c_step := by
  have h1 : p * t_min ≤ p * t_eff := Nat.mul_le_mul_left p h_ge
  have h2 : p * t_min * c_step ≤ p * t_eff * c_step := Nat.mul_le_mul_right c_step h1
  exact Nat.le_trans h_base h2

/-- Theorem 9: Synchronized cooldown refresh cap.
    If each eigenbasis refresh enforces a support-lock cooldown of c steps before the
    next refresh can fire, then r >= 1 refreshes spaced across horizon n satisfy
    (r - 1) * (c + 1) + 1 <= n  ==>  r * (c + 1) <= n + c. -/
theorem synchronized_cooldown_refresh_cap
    (r c n : Nat)
    (hr : 1 ≤ r)
    (h_sched : (r - 1) * (c + 1) + 1 ≤ n) :
    r * (c + 1) ≤ n + c := by
  have h_expand : r * (c + 1) = (r - 1) * (c + 1) + (c + 1) := by
    calc r * (c + 1)
        = ((r - 1) + 1) * (c + 1) := by rw [Nat.sub_add_cancel hr]
      _ = (r - 1) * (c + 1) + 1 * (c + 1) := Nat.add_mul (r - 1) 1 (c + 1)
      _ = (r - 1) * (c + 1) + (c + 1) := by rw [Nat.one_mul]
  rw [h_expand]
  omega

end SoapT24Proofs
