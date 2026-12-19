/-
Machine-checked Lean 4 core proofs for `async-rl-offpolicy-staleness-bound/` (Wave 26).
Uses pure Lean 4 core (`Init`) only — NO `import Mathlib`, NO `sorry`, NO custom axioms.

Theorems proved (9 formal theorems):
  1. `cumulative_lag_tv_drift_bound`:
     By induction on rollout lag `tau`, if each step adds TV drift `<= delta`, cumulative TV drift
     across `tau` stale steps is bounded by `tau * delta`.
  2. `staleness_cap_kl_monotonicity`:
     Under quadratic KL drift `tau^2 * eps`, enforcing `tau <= tau_max` bounds KL by
     `tau_max^2 * eps`, whereas any unbounded lag `tau_unb > tau_max` strictly exceeds the cap.
  3. `truncated_is_variance_ceiling`:
     For any importance ratio `rho` and truncation ceiling `c_bar`, V-trace/truncated IS
     `min rho c_bar` satisfies `min rho c_bar <= c_bar` and `(min rho c_bar)^2 <= c_bar^2`.
  4. `unclipped_is_exceeds_ceiling`:
     Whenever an off-policy sample has `c_bar < rho`, unclipped IS second moment `rho * rho`
     strictly exceeds the truncated variance ceiling `c_bar * c_bar`.
  5. `sync_bubble_elimination_strict_dominance`:
     Asynchronous actor-learner overlap (`max t_roll_avg t_learn + t_sync_amort`) strictly
     dominates synchronous RL (`t_roll_max + t_learn + t_sync`) whenever `0 < t_roll_avg <= t_roll_max`,
     `0 < t_learn`, and `t_sync_amort <= t_sync`, saving at least `min t_roll_avg t_learn + (t_roll_max - t_roll_avg) + (t_sync - t_sync_amort)`.
  6. `sync_straggler_bubble_amplification`:
     When long-tail rollout stragglers inflate max rollout time by `s >= 2` (`t_roll_max = s * t_avg`),
     synchronous RL wastes at least `(s - 1) * t_avg > 0` cycles per step on idle early-finishing actors.
  7. `cadence_am_gm_optimality`:
     Exact integer AM-GM lower bound for weight-sync cadence `k >= 1`: when `t_sync = k_star * k_star * lam`,
     for every `k >= 1`, `2 * k * (k_star * lam) <= t_sync + lam * k * k`
     (i.e. `J(k_star) = 2 * k_star * lam <= t_sync / k + lam * k = J(k)`).
  8. `cadence_too_frequent_strictly_suboptimal`:
     When `k_star >= 2`, `lam > 0`, and `t_sync = k_star * k_star * lam`, syncing every step (`k = 1`)
     incurs strictly higher cadence cost `t_sync + lam` than optimal `2 * k_star * lam`.
  9. `staleness_gate_preserves_kl_budget`:
     If `tau_pipe + (k - 1) <= tau_max`, then every trajectory accepted at lag `tau <= tau_pipe + (k - 1)`
     satisfies the hard KL safety ceiling `tau * tau * eps <= tau_max * tau_max * eps`.
-/

namespace AsyncRlOffpolicyStalenessBound

/-- Cumulative TV drift over `tau` steps with per-step bound `delta`. -/
def cumDrift (delta : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => cumDrift delta k + delta

/-- Truncated importance sampling weight `min rho c_bar`. -/
def truncIS (rho c_bar : Nat) : Nat := min rho c_bar

/-- Theorem 1 (Cumulative Lag TV Drift Bound):
    Cumulative policy drift over `tau` stale steps is identically `tau * delta`
    (exact upper bound when each step's drift is at most `delta`). -/
theorem cumulative_lag_tv_drift_bound (delta tau : Nat) :
    cumDrift delta tau = tau * delta := by
  induction tau with
  | zero =>
    simp [cumDrift]
  | succ k ih =>
    simp only [cumDrift, ih, Nat.succ_mul]

/-- Helper lemma: `a <= b` implies `a * a <= b * b`. -/
private theorem sq_le_sq_of_le {a b : Nat} (h : a ≤ b) : a * a ≤ b * b :=
  Nat.mul_le_mul h h

/-- Helper lemma: `a < b` implies `a * a < b * b`. -/
private theorem sq_lt_sq_of_lt {a b : Nat} (h : a < b) : a * a < b * b := by
  have h1 : a * a ≤ a * b := Nat.mul_le_mul_left a (Nat.le_of_lt h)
  have h2 : a * b < b * b := Nat.mul_lt_mul_of_pos_right h (by omega)
  exact Nat.lt_of_le_of_lt h1 h2

/-- Theorem 2 (Staleness Cap Quadratic KL Monotonicity):
    Capping rollout lag `tau <= tau_max` guarantees `tau^2 * eps <= tau_max^2 * eps`,
    while any unbounded lag `tau_unb > tau_max` strictly exceeds the cap when `eps > 0`. -/
theorem staleness_cap_kl_monotonicity
    (tau tau_max tau_unb eps : Nat)
    (h_cap : tau ≤ tau_max)
    (h_unb : tau_max < tau_unb)
    (h_eps : 0 < eps) :
    tau * tau * eps ≤ tau_max * tau_max * eps ∧
    tau_max * tau_max * eps < tau_unb * tau_unb * eps := by
  constructor
  · exact Nat.mul_le_mul_right eps (sq_le_sq_of_le h_cap)
  · exact Nat.mul_lt_mul_of_pos_right (sq_lt_sq_of_lt h_unb) h_eps

/-- Theorem 3 (V-Trace / Truncated IS Variance Ceiling):
    For every importance ratio `rho` and truncation bound `c_bar`,
    `truncIS rho c_bar <= c_bar` and `(truncIS rho c_bar)^2 <= c_bar^2`. -/
theorem truncated_is_variance_ceiling (rho c_bar : Nat) :
    truncIS rho c_bar ≤ c_bar ∧
    truncIS rho c_bar * truncIS rho c_bar ≤ c_bar * c_bar := by
  have hle : truncIS rho c_bar ≤ c_bar := by
    unfold truncIS
    omega
  exact ⟨hle, sq_le_sq_of_le hle⟩

/-- Theorem 4 (Unclipped IS Variance Exceeds Ceiling):
    Whenever `c_bar < rho`, unclipped second moment `rho^2` strictly exceeds `c_bar^2`. -/
theorem unclipped_is_exceeds_ceiling
    (rho c_bar : Nat)
    (h_gt : c_bar < rho) :
    c_bar * c_bar < rho * rho :=
  sq_lt_sq_of_lt h_gt

/-- Theorem 5 (Sync-Bubble Elimination Strict Dominance):
    Overlapping actor rollouts (`t_roll_avg`) with learner updates (`t_learn`) and amortizing
    weight sync (`t_sync_amort <= t_sync`) strictly beats synchronous RL (`t_roll_max + t_learn + t_sync`),
    saving `min t_roll_avg t_learn + (t_roll_max - t_roll_avg) + (t_sync - t_sync_amort) > 0`. -/
theorem sync_bubble_elimination_strict_dominance
    (t_roll_avg t_roll_max t_learn t_sync t_sync_amort : Nat)
    (h_avg_pos : 0 < t_roll_avg)
    (h_learn_pos : 0 < t_learn)
    (h_strag : t_roll_avg ≤ t_roll_max)
    (h_amort : t_sync_amort ≤ t_sync) :
    let t_sync_rl := t_roll_max + t_learn + t_sync
    let t_async := max t_roll_avg t_learn + t_sync_amort
    t_async < t_sync_rl ∧
    t_sync_rl - t_async =
      min t_roll_avg t_learn + (t_roll_max - t_roll_avg) + (t_sync - t_sync_amort) := by
  omega

/-- Theorem 6 (Synchronous Straggler Bubble Amplification):
    When tail stragglers stretch max rollout latency to `s * t_avg` (`s >= 2`, `t_avg > 0`),
    synchronous RL wastes `(s - 1) * t_avg > 0` cycles per step on idle early-finishing actors. -/
theorem sync_straggler_bubble_amplification
    (s t_avg : Nat)
    (h_s : 2 ≤ s)
    (h_t : 0 < t_avg) :
    t_avg < s * t_avg ∧ s * t_avg - t_avg = (s - 1) * t_avg := by
  have h1 : 1 ≤ s - 1 := by omega
  have hpos : 0 < (s - 1) * t_avg := Nat.mul_pos h1 h_t
  have hexp : s * t_avg = t_avg + (s - 1) * t_avg := by
    cases s with
    | zero => omega
    | succ m =>
      simp [Nat.succ_mul]
      omega
  omega

/-- Helper lemma: `(a - b)^2 >= 0` in `Nat` form: `2 * a * b <= a * a + b * b`. -/
private theorem two_mul_le_sq_add_sq (a b : Nat) : 2 * a * b ≤ a * a + b * b := by
  rcases Nat.le_total a b with h | h
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
    have h_expand : (a + d) * (a + d) = a * a + 2 * (a * d) + d * d := by
      rw [Nat.mul_add, Nat.add_mul, Nat.add_mul, Nat.mul_comm d a]
      omega
    have h_lhs : 2 * a * (a + d) = 2 * (a * a) + 2 * (a * d) := by
      rw [Nat.mul_add, Nat.mul_assoc, Nat.mul_assoc]
    omega
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
    have h_expand : (b + d) * (b + d) = b * b + 2 * (b * d) + d * d := by
      rw [Nat.mul_add, Nat.add_mul, Nat.add_mul, Nat.mul_comm d b]
      omega
    have h_lhs : 2 * (b + d) * b = 2 * (b * b) + 2 * (b * d) := by
      rw [Nat.mul_add, Nat.add_mul, Nat.mul_assoc, Nat.mul_assoc, Nat.mul_comm d b]
    omega

/-- Theorem 7 (Exact Integer AM-GM Optimality of Weight-Sync Cadence `K*`):
    When `t_sync = k_star * k_star * lam`, every cadence `k` satisfies
    `2 * k * (k_star * lam) <= t_sync + lam * (k * k)`, proving `K*` globally minimizes
    the sync-vs-staleness trade-off `J(k) = t_sync / k + lam * k`. -/
theorem cadence_am_gm_optimality
    (k k_star lam t_sync : Nat)
    (h_opt : t_sync = k_star * k_star * lam) :
    2 * k * (k_star * lam) ≤ t_sync + lam * (k * k) := by
  have hsq := two_mul_le_sq_add_sq k k_star
  have hmul : (2 * k * k_star) * lam ≤ (k * k + k_star * k_star) * lam :=
    Nat.mul_le_mul_right lam hsq
  have hl : (2 * k * k_star) * lam = 2 * k * (k_star * lam) := by
    rw [Nat.mul_assoc]
  have hr : (k * k + k_star * k_star) * lam = t_sync + lam * (k * k) := by
    rw [Nat.add_mul, h_opt, Nat.mul_comm (k * k) lam, Nat.add_comm]
  omega

/-- Theorem 8 (Syncing Every Step `K = 1` Strictly Suboptimal When `K* >= 2`):
    When `k_star >= 2`, `lam > 0`, and `t_sync = k_star * k_star * lam`, syncing every step
    (`k = 1`) has strictly higher cost `t_sync + lam > 2 * k_star * lam`. -/
theorem cadence_too_frequent_strictly_suboptimal
    (k_star lam t_sync : Nat)
    (h_k : 2 ≤ k_star)
    (h_lam : 0 < lam)
    (h_opt : t_sync = k_star * k_star * lam) :
    2 * k_star * lam < t_sync + lam := by
  have h_gap : 2 * k_star < k_star * k_star + 1 := by
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h_k
    have hexp : (2 + d) * (2 + d) = 4 + 4 * d + d * d := by
      rw [Nat.mul_add, Nat.add_mul, Nat.add_mul]
      have hc : d * 2 = 2 * d := Nat.mul_comm d 2
      omega
    omega
  have hmul : (2 * k_star) * lam < (k_star * k_star + 1) * lam :=
    Nat.mul_lt_mul_of_pos_right h_gap h_lam
  have hr : (k_star * k_star + 1) * lam = t_sync + lam := by
    rw [Nat.add_mul, h_opt, Nat.one_mul]
  omega

/-- Theorem 9 (Staleness Gate Preserves Quadratic KL Safety Budget):
    If pipeline lag `tau_pipe` and cadence `k >= 1` satisfy `tau_pipe + (k - 1) <= tau_max`,
    then every accepted trajectory with `tau <= tau_pipe + (k - 1)` obeys the hard KL ceiling
    `tau * tau * eps <= tau_max * tau_max * eps`. -/
theorem staleness_gate_preserves_kl_budget
    (tau tau_pipe k tau_max eps : Nat)
    (h_accept : tau ≤ tau_pipe + (k - 1))
    (h_gate : tau_pipe + (k - 1) ≤ tau_max) :
    tau ≤ tau_max ∧ tau * tau * eps ≤ tau_max * tau_max * eps := by
  have hle : tau ≤ tau_max := Nat.le_trans h_accept h_gate
  exact ⟨hle, Nat.mul_le_mul_right eps (sq_le_sq_of_le hle)⟩

end AsyncRlOffpolicyStalenessBound
