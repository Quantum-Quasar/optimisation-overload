/-
  Optimal Shared-vs-Routed MoE Capacity Allocation (`ShareRoute-CapOpt`)
  Formal Verification in Pure Lean 4 Core (`Init` only — zero Mathlib, zero axioms).

  Formalizes:
    1. Exact active-parameter & active-FLOP conservation under fixed budget A = E_s + k
    2. All-to-All communication byte reduction proportional to k / (E_s + k)
    3. Strict All-to-All reduction and exact saved bytes for E_s > 0
    4. Common-knowledge parameter redundancy elimination across N_r routed experts
    5. Effective specialized routed capacity gain when common knowledge is factored out
    6. Compute-communication overlap latency hiding bound for local shared experts
    7. Optimal shared fraction dominance under fixed active FLOPs
    8. Total sparse capacity dominance over equal-FLOP Dense FFN
-/

namespace ShareRouteCapOpt

/-- 1. Exact active-parameter & active-FLOP conservation:
    Splitting fixed active expert budget `A = E_s + k` between `E_s` always-active shared experts
    and `k` top-k routed experts preserves total active parameters `A * P_e` identically to
    both Pure Routed MoE (`E_s = 0, k = A`) and Dense FFN (`E_s = A, k = 0`). -/
theorem active_param_conservation
    (E_s k A P_e : Nat)
    (h_budget : E_s + k = A) :
    E_s * P_e + k * P_e = A * P_e := by
  rw [← Nat.add_mul, h_budget]

/-- 2. Exact All-to-All byte reduction ratio `k / (E_s + k)`:
    Since shared experts execute locally on every EP rank with zero cross-rank dispatch,
    All-to-All volume `V_a2a(E_s, k) = k * B` satisfies
    `V_a2a(E_s, k) * (E_s + k) = V_a2a(0, E_s + k) * k`. -/
theorem a2a_byte_reduction_ratio
    (E_s k B : Nat) :
    (k * B) * (E_s + k) = ((E_s + k) * B) * k := by
  calc
    (k * B) * (E_s + k) = (E_s + k) * (k * B) := Nat.mul_comm _ _
    _ = (E_s + k) * (B * k) := by rw [Nat.mul_comm k B]
    _ = ((E_s + k) * B) * k := (Nat.mul_assoc _ _ _).symm

/-- 3. Strict All-to-All volume reduction for any positive shared expert count `E_s > 0`:
    Under fixed active budget `A = E_s + k` and positive per-expert token bytes `B > 0`,
    All-to-All volume is strictly smaller than Pure Routed MoE (`A * B`). -/
theorem a2a_strict_reduction_positive_shared
    (E_s k A B : Nat)
    (h_budget : E_s + k = A)
    (h_es : 0 < E_s)
    (h_B : 0 < B) :
    k * B < A * B := by
  have h_k_lt_A : k < A := by omega
  exact Nat.mul_lt_mul_of_pos_right h_k_lt_A h_B

/-- 4. Exact All-to-All byte savings:
    Allocating `E_s` shared experts out of `E_s + k` active experts eliminates exactly `E_s * B`
    All-to-All bytes per layer per step. -/
theorem a2a_saved_bytes_exact
    (E_s k B : Nat) :
    (E_s + k) * B - k * B = E_s * B := by
  rw [Nat.add_mul, Nat.add_sub_cancel]

/-- 5. Common-knowledge parameter redundancy elimination bound:
    In Pure Routed MoE with `N_r >= 2` routed experts, duplicating common-knowledge capacity
    `C_common` in every routed expert consumes `N_r * C_common` parameters. Factoring it into
    a single shared pool saves `(N_r - 1) * C_common >= C_common` parameters. -/
theorem redundancy_elimination_bound
    (N_r C_common : Nat)
    (h_Nr : 2 ≤ N_r) :
    C_common ≤ N_r * C_common - C_common := by
  have h1 : 1 * C_common ≤ (N_r - 1) * C_common := by
    apply Nat.mul_le_mul_right
    omega
  rw [Nat.one_mul] at h1
  have h2 : (N_r - 1) * C_common = N_r * C_common - C_common := by
    rw [Nat.sub_mul, Nat.one_mul]
  rw [← h2]
  exact h1

/-- 6. Effective specialized routed capacity gain:
    When each routed expert of capacity `P_e` previously spent `r <= P_e` units duplicating
    common knowledge, factoring common knowledge into shared experts raises the effective
    specialized capacity of `k` active routed experts by exactly `k * r`. -/
theorem effective_routed_capacity_gain
    (k P_e r : Nat)
    (h_r : r ≤ P_e) :
    k * (P_e - r) + k * r = k * P_e := by
  rw [← Nat.mul_add, Nat.sub_add_cancel h_r]

/-- 7. Compute-communication overlap latency hiding bound:
    Executing local shared experts (time `t_s > 0`) concurrently with routed All-to-All
    (time `t_c > 0`) yields wall-clock time `max t_s t_c`, strictly faster than serialized
    execution `t_s + t_c`. -/
theorem overlap_latency_hiding_bound
    (t_s t_c : Nat)
    (h_s : 0 < t_s)
    (h_c : 0 < t_c) :
    max t_s t_c < t_s + t_c := by
  omega

/-- 8. Optimal shared fraction dominance under fixed active FLOPs:
    Model total layer objective (reconstruction loss + communication penalty) at integer
    shared allocation `E_s` (with `k = A - E_s`) as:
      `L(E_s) = W_loss * (E_s - E_opt)^2 + W_comm * (A - E_s)` (in `Int`).
    Whenever `E_s` deviates from `E_opt` by `d = E_s - E_opt` and the specialization/coverage
    curvature satisfies `W_loss * d^2 > W_comm * d` (e.g., over-sharing past `E_opt` where
    marginal specialization loss exceeds marginal A2A savings, or under-sharing `d < 0` where
    both loss and A2A worsen), `L(E_opt) < L(E_s)`. -/
theorem optimal_shared_fraction_dominance
    (A E_opt E_s W_loss W_comm : Int)
    (h_curv : W_comm * (E_s - E_opt) < W_loss * ((E_s - E_opt) * (E_s - E_opt))) :
    W_comm * (A - E_opt) <
      W_loss * ((E_s - E_opt) * (E_s - E_opt)) + W_comm * (A - E_s) := by
  have h_diff :
      W_comm * (A - E_opt) - W_comm * (A - E_s) = W_comm * (E_s - E_opt) := by
    rw [← Int.mul_sub]
    have h2 : (A - E_opt) - (A - E_s) = E_s - E_opt := by omega
    rw [h2]
  omega

/-- 9. Total sparse capacity dominance over equal-FLOP Dense FFN:
    With fixed active budget `A = E_s + k`, if the routed expert pool has `N_r > k` experts
    and `P_e > 0`, total stored capacity `(E_s + N_r) * P_e` strictly exceeds the equal-FLOP
    Dense FFN capacity `A * P_e`. -/
theorem total_sparse_capacity_dominates_dense
    (E_s k N_r A P_e : Nat)
    (h_budget : E_s + k = A)
    (h_sparse : k < N_r)
    (h_Pe : 0 < P_e) :
    A * P_e < (E_s + N_r) * P_e := by
  have h_tot : A < E_s + N_r := by omega
  exact Nat.mul_lt_mul_of_pos_right h_tot h_Pe

end ShareRouteCapOpt
