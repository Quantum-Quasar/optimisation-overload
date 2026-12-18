/-
Machine-checked Lean 4 core proofs for `kv-tiering-cxl-nvme/` (Audit Sec 4.2).
Uses pure Lean 4.36.0 core (`Init`) only — zero Mathlib, zero `sorry`, zero custom axioms.

Theorems proved:
  1. `lookahead_hiding_sufficiency`:
     If lookahead depth `delta` satisfies `delta * t_layer >= t_fetch`, then exposed
     layer fetch stall `t_fetch - delta * t_layer = 0`.
  2. `lookahead_ceiling_minimality`:
     For any `t_layer > 0` and `t_fetch > 0`, the exact ceiling
     `delta_star = (t_fetch + t_layer - 1) / t_layer` satisfies both hiding sufficiency
     (`t_fetch <= delta_star * t_layer`) and strict minimality
     (`(delta_star - 1) * t_layer < t_fetch`).
  3. `fetch_vs_recompute_threshold_optimality` & `fetch_vs_recompute_strict_savings`:
     In scaled integer arithmetic (probability `p <= S` with scale `S > 0`),
     whenever `p * t_recompute >= S * (t_write + t_read)` (the `TierGate-KV`
     amortization threshold), the expected net latency savings
     `p * t_recompute >= S * t_write + p * t_read` is non-negative, and strictly
     positive whenever `p < S` and `t_read > 0`.
  4. `admission_filter_net_savings_monotonicity`:
     Whenever NVMe fetch beats recomputation (`t_read < t_recompute`), expected net
     savings `p * (t_recompute - t_read)` is strictly monotonically increasing in
     reuse probability `p`, proving that admitting higher-reuse pages strictly
     dominates admitting lower-reuse pages.
  5. `three_tier_capacity_bound` & `three_tier_migration_conservation`:
     In a 3-tier hierarchy (HBM, DRAM/CXL, NVMe) with capacities `(c0, c1, c2)` and
     disjoint occupancies `(n0, n1, n2)` satisfying `n_i <= c_i`, total resident pages
     never exceed `c0 + c1 + c2`, and any page migration of `k` and `m` pages between
     tiers conserves total resident pages `n0 + n1 + n2` identically.
  6. `iops_wall_bandwidth_collapse`:
     When small-page IOPS bandwidth `iops_max * s_small < bw_seq` while coalesced
     chunk bandwidth `iops_max * s_large >= bw_seq`, effective small-page bandwidth
     `min bw_seq (iops_max * s_small)` is strictly less than coalesced bandwidth
     `min bw_seq (iops_max * s_large) = bw_seq`.
-/

namespace KvTieringCxlNvme

/-- Theorem 1 (Lookahead Hiding Sufficiency):
    If asynchronous prefetch lookahead `delta` layers ahead provides overlap window
    `delta * t_layer >= t_fetch`, then exposed fetch stall `t_fetch - delta * t_layer`
    is identically zero. -/
theorem lookahead_hiding_sufficiency
    (delta t_layer t_fetch : Nat)
    (h_cover : t_fetch ≤ delta * t_layer) :
    t_fetch - delta * t_layer = 0 := by
  omega

/-- Theorem 2 (Exact Ceiling Optimality of `delta* = ceil(T_fetch / T_layer)`):
    For positive `t_layer > 0` and `t_fetch > 0`, the integer ceiling
    `delta_star = (t_fetch + t_layer - 1) / t_layer` satisfies both:
    (a) Sufficiency: `t_fetch <= delta_star * t_layer`
    (b) Minimality: `(delta_star - 1) * t_layer < t_fetch`. -/
theorem lookahead_ceiling_minimality
    (t_fetch t_layer : Nat)
    (h_fetch : 0 < t_fetch)
    (h_layer : 0 < t_layer) :
    t_fetch ≤ ((t_fetch + t_layer - 1) / t_layer) * t_layer ∧
      (((t_fetch + t_layer - 1) / t_layer) - 1) * t_layer < t_fetch := by
  have h_div :
      ((t_fetch + t_layer - 1) / t_layer) * t_layer + (t_fetch + t_layer - 1) % t_layer
        = t_fetch + t_layer - 1 := by
    have h0 := Nat.div_add_mod (t_fetch + t_layer - 1) t_layer
    rw [Nat.mul_comm] at h0
    exact h0
  have h_mod_lt : (t_fetch + t_layer - 1) % t_layer < t_layer :=
    Nat.mod_lt _ h_layer
  have h_pos : 1 ≤ (t_fetch + t_layer - 1) / t_layer := by
    have h_ge : 1 * t_layer ≤ t_fetch + t_layer - 1 := by omega
    exact (Nat.le_div_iff_mul_le h_layer).mpr h_ge
  have h_sub_mul :
      (((t_fetch + t_layer - 1) / t_layer) - 1) * t_layer + t_layer
        = ((t_fetch + t_layer - 1) / t_layer) * t_layer := by
    have h1 : (((t_fetch + t_layer - 1) / t_layer) - 1) + 1 = (t_fetch + t_layer - 1) / t_layer := by
      omega
    calc
      (((t_fetch + t_layer - 1) / t_layer) - 1) * t_layer + t_layer
          = (((t_fetch + t_layer - 1) / t_layer) - 1) * t_layer + 1 * t_layer := by rw [Nat.one_mul]
      _ = ((((t_fetch + t_layer - 1) / t_layer) - 1) + 1) * t_layer := by rw [Nat.add_mul]
      _ = ((t_fetch + t_layer - 1) / t_layer) * t_layer := by rw [h1]
  constructor
  · omega
  · omega

/-- Theorem 3a (`TierGate-KV` Amortization Threshold Non-Negative Net Savings):
    In integer-scaled probability arithmetic (scale `S > 0`, `p <= S`),
    whenever `p * t_recompute >= S * (t_write + t_read)`, the expected cost of
    caching (`S * t_write + p * t_read`) never exceeds the expected recompute
    savings (`p * t_recompute`). -/
theorem fetch_vs_recompute_threshold_optimality
    (p S t_write t_read t_recompute : Nat)
    (h_prob : p ≤ S)
    (h_thresh : S * (t_write + t_read) ≤ p * t_recompute) :
    S * t_write + p * t_read ≤ p * t_recompute := by
  have h_read : p * t_read ≤ S * t_read := Nat.mul_le_mul_right t_read h_prob
  have h_dist : S * (t_write + t_read) = S * t_write + S * t_read := Nat.mul_add S t_write t_read
  omega

/-- Theorem 3b (`TierGate-KV` Strict Positive Savings under Partial Reuse):
    If `p < S` and `t_read > 0`, meeting the conservative amortization threshold
    `p * t_recompute >= S * (t_write + t_read)` guarantees strictly positive net
    savings `S * t_write + p * t_read < p * t_recompute`. -/
theorem fetch_vs_recompute_strict_savings
    (p S t_write t_read t_recompute : Nat)
    (h_prob_lt : p < S)
    (h_read_pos : 0 < t_read)
    (h_thresh : S * (t_write + t_read) ≤ p * t_recompute) :
    S * t_write + p * t_read < p * t_recompute := by
  have h_read_lt : p * t_read < S * t_read := Nat.mul_lt_mul_of_pos_right h_prob_lt h_read_pos
  have h_dist : S * (t_write + t_read) = S * t_write + S * t_read := Nat.mul_add S t_write t_read
  omega

/-- Theorem 4 (Admission-Filter Net-Savings Monotonicity):
    Whenever NVMe fetch is strictly cheaper than on-GPU recomputation
    (`t_read < t_recompute`), the gross expected reuse benefit
    `p * (t_recompute - t_read)` is strictly monotonically increasing in reuse
    probability `p`. -/
theorem admission_filter_net_savings_monotonicity
    (p1 p2 t_read t_recompute : Nat)
    (h_fetch_wins : t_read < t_recompute)
    (h_p_lt : p1 < p2) :
    p1 * (t_recompute - t_read) < p2 * (t_recompute - t_read) := by
  have h_diff_pos : 0 < t_recompute - t_read := by omega
  exact Nat.mul_lt_mul_of_pos_right h_p_lt h_diff_pos

/-- Theorem 5a (3-Tier Capacity Conservation Upper Bound):
    If disjoint resident occupancies `(n0, n1, n2)` respect per-tier capacities
    `(c0, c1, c2)`, total resident pages never exceed `c0 + c1 + c2`. -/
theorem three_tier_capacity_bound
    (n0 n1 n2 c0 c1 c2 : Nat)
    (h0 : n0 ≤ c0) (h1 : n1 ≤ c1) (h2 : n2 ≤ c2) :
    n0 + n1 + n2 ≤ c0 + c1 + c2 := by
  omega

/-- Theorem 5b (3-Tier Migration Conservation Invariant):
    Migrating `k` pages from Tier 1 (DRAM/CXL) to Tier 0 (HBM) and `m` pages
    from Tier 1 to Tier 2 (NVMe), assuming `k + m <= n1`, conserves total
    resident pages `n0 + n1 + n2` identically. -/
theorem three_tier_migration_conservation
    (n0 n1 n2 k m : Nat)
    (h_avail : k + m ≤ n1) :
    (n0 + k) + (n1 - k - m) + (n2 + m) = n0 + n1 + n2 := by
  omega

/-- Theorem 6 (IOPS-Wall Bandwidth Collapse for Small 4 KB Pages):
    When small-page IOPS throughput `iops_max * s_small` falls strictly below
    sequential SSD bandwidth `bw_seq`, while coalesced chunk throughput
    `iops_max * s_large >= bw_seq`, effective small-page bandwidth is strictly
    dominated by coalesced bandwidth. -/
theorem iops_wall_bandwidth_collapse
    (bw_seq iops_max s_small s_large : Nat)
    (h_small_wall : iops_max * s_small < bw_seq)
    (h_large_sat : bw_seq ≤ iops_max * s_large) :
    min bw_seq (iops_max * s_small) < min bw_seq (iops_max * s_large) := by
  omega

end KvTieringCxlNvme
