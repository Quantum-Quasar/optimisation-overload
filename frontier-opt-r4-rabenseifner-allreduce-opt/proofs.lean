/-
  proofs.lean — Machine-Checked Lean 4 Core Proofs for `frontier-opt-r4-rabenseifner-allreduce-opt/`.
  Pure Lean 4 core (`Init` only — ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s).

  Formalizes and machine-checks 12 core theorems for Rabenseifner Recursive Halving-Doubling
  AllReduce vs Ring AllReduce:
    1. `pow2_pos`:
       `0 < 2 ^ k` for all `k`.
    2. `geom_sum_exact`:
       Exact geometric series `sum_{j=0}^{k-1} 2^j + 1 = 2^k` (`geomSum k + 1 = 2^k`).
    3. `rabenseifner_rs_bandwidth_conservation`:
       Exact Reduce-Scatter bandwidth conservation `sum_{j=0}^{k-1} M / 2^{j+1} = M * (P-1)/P`
       over integer-scaled `M = c * 2^k` (`P = 2^k`).
    4. `rabenseifner_total_bandwidth_matches_ring`:
       Total Rabenseifner AllReduce volume `2 * (c * geomSum k)` is strictly identical to
       Ring AllReduce volume `2 * (c * (2^k - 1))` for all `k, c`.
    5. `pow2_strictly_gt_linear_add_one`:
       For all `k >= 2`, `k + 1 < 2 ^ k`.
    6. `rabenseifner_latency_hops_strictly_beat_ring`:
       For all `k >= 2` (`P = 2^k >= 4`), Rabenseifner hops `2 * k` are strictly smaller
       than Ring hops `2 * (2^k - 1)`.
    7. `rabenseifner_eliminated_hops_positive`:
       Redundant hops eliminated `2 * (2^k - 1) - 2 * k > 0` for all `k >= 2`.
    8. `rabenseifner_1024_gpu_102x_hop_reduction`:
       At `P = 1024` (`k = 10`), Ring requires `2046` hops vs Rabenseifner `20` hops
       (eliminating `2026` hops, a strict `> 102x` latency hop reduction).
    9. `rabenseifner_strictly_beats_ring_same_bw`:
       Under equal per-byte transfer cost `beta` and `alpha > 0`, Rabenseifner strictly
       beats Ring in total wall-clock time for every `k >= 2` and every message volume `V`.
   10. `ring_vs_rabenseifner_crossover_message_size`:
       Exact crossover message size `M*` when Ring has lower per-byte contention cost
       `beta_ring < beta_rab` while Rabenseifner has fewer hops `h_rab < h_ring`:
       Rabenseifner strictly wins for `M < M*`, Ring strictly wins for `M > M*`.
   11. `naive_binary_tree_bandwidth_penalty`:
       Naive binary-tree AllReduce (`2 * k * M` bytes) strictly wastes bandwidth vs
       Rabenseifner (`2 * ((P - 1)/P) * M`) for all `k >= 2`.
   12. `xor_partner_involution_and_distinct`:
       Bitwise XOR pairing `r ^^^ (2 ^ j)` is a fixed-point-free involution on ranks,
       guaranteeing exact disjoint pairwise matching at every recursive stage.
-/

namespace RabenseifnerAllReduce

/-- Geometric sum `geomSum k = sum_{j=0}^{k-1} 2^j = 2^k - 1`. -/
def geomSum : Nat → Nat
  | 0 => 0
  | k + 1 => geomSum k + 2 ^ k

/-- Theorem 1 (Positivity of Powers of Two): `0 < 2 ^ k` for all `k`. -/
theorem pow2_pos (k : Nat) : 0 < 2 ^ k := by
  induction k with
  | zero => decide
  | succ n ih =>
    rw [Nat.pow_succ]
    omega

/-- Theorem 2 (Exact Geometric Sum Identity):
    `sum_{j=0}^{k-1} 2^j + 1 = 2^k`, i.e., `geomSum k = 2^k - 1`. -/
theorem geom_sum_exact (k : Nat) : geomSum k + 1 = 2 ^ k := by
  induction k with
  | zero => decide
  | succ n ih =>
    simp only [geomSum, Nat.pow_succ]
    omega

/-- Theorem 3 (Exact Reduce-Scatter Geometric Bandwidth Conservation):
    For `P = 2^k` ranks and message size `M = c * 2^k`, the recursive-halving
    Reduce-Scatter volume `c * geomSum k` satisfies exact cleared-denominator equality
      `P * V_RS = M * (P - 1)`, i.e., `V_RS = M * (P - 1) / P`. -/
theorem rabenseifner_rs_bandwidth_conservation (k c : Nat) :
    2 ^ k * (c * geomSum k) = (c * 2 ^ k) * (2 ^ k - 1) := by
  have hg : geomSum k = 2 ^ k - 1 := by
    have h := geom_sum_exact k
    omega
  rw [hg]
  ac_rfl

/-- Theorem 4 (Exact Bandwidth Optimality — Rabenseifner Matches Ring Identically):
    Total Rabenseifner AllReduce volume (Reduce-Scatter + AllGather) `2 * (c * geomSum k)`
    is strictly equal to Ring AllReduce volume `2 * (c * (2^k - 1))` for all `k, c`. -/
theorem rabenseifner_total_bandwidth_matches_ring (k c : Nat) :
    2 * (c * geomSum k) = 2 * (c * (2 ^ k - 1)) := by
  have hg : geomSum k = 2 ^ k - 1 := by
    have h := geom_sum_exact k
    omega
  rw [hg]

/-- Theorem 5 (Exponential vs Linear Growth):
    For all `k >= 2`, `k + 1 < 2 ^ k`. -/
theorem pow2_strictly_gt_linear_add_one (k : Nat) (hk : 2 ≤ k) :
    k + 1 < 2 ^ k := by
  induction k with
  | zero => omega
  | succ n ih =>
    by_cases hn : n < 2
    · have : n = 1 := by omega
      subst this
      decide
    · have hih : n + 1 < 2 ^ n := ih (by omega)
      rw [Nat.pow_succ]
      omega

/-- Theorem 6 (Strict Latency Hop Dominance `2k < 2(2^k - 1)` for `k >= 2`):
    For every cluster size `P = 2^k >= 4`, Rabenseifner's `2 * log2(P)` latency hops
    are strictly fewer than Ring AllReduce's `2 * (P - 1)` hops. -/
theorem rabenseifner_latency_hops_strictly_beat_ring (k : Nat) (hk : 2 ≤ k) :
    2 * k < 2 * (2 ^ k - 1) := by
  have h := pow2_strictly_gt_linear_add_one k hk
  omega

/-- Theorem 7 (Strictly Positive Eliminated Redundant Latency Hops):
    For every `k >= 2`, Rabenseifner eliminates `2 * (2^k - 1) - 2 * k > 0` redundant hops. -/
theorem rabenseifner_eliminated_hops_positive (k : Nat) (hk : 2 ≤ k) :
    0 < 2 * (2 ^ k - 1) - 2 * k := by
  have h := rabenseifner_latency_hops_strictly_beat_ring k hk
  omega

/-- Theorem 8 (Exact 1024-GPU `> 102x` Latency Hop Reduction):
    At `P = 1024` (`k = 10`), Ring executes `2046` hops vs Rabenseifner `20` hops,
    eliminating `2026` hops (`102 * 20 < 2046`, i.e., `102.3x` reduction). -/
theorem rabenseifner_1024_gpu_102x_hop_reduction :
    2 * (2 ^ 10 - 1) = 2046 ∧
    2 * 10 = 20 ∧
    2 * (2 ^ 10 - 1) - 2 * 10 = 2026 ∧
    102 * (2 * 10) < 2 * (2 ^ 10 - 1) := by
  decide

/-- Theorem 9 (Strict Wall-Clock Dominance Under Equal Per-Byte Cost):
    When Rabenseifner and Ring share identical per-byte transfer time `beta` and
    link startup latency `alpha > 0`, Rabenseifner strictly beats Ring for all `k >= 2`
    and every message volume `V`. -/
theorem rabenseifner_strictly_beats_ring_same_bw (k alpha V beta : Nat)
    (hk : 2 ≤ k) (halpha : 0 < alpha) :
    (2 * k) * alpha + V * beta < (2 * (2 ^ k - 1)) * alpha + V * beta := by
  have hlt := rabenseifner_latency_hops_strictly_beat_ring k hk
  have hmul : (2 * k) * alpha < (2 * (2 ^ k - 1)) * alpha :=
    Nat.mul_lt_mul_of_pos_right hlt halpha
  exact Nat.add_lt_add_right hmul (V * beta)

/-- Theorem 10 (Exact Crossover Message Size `M*` Between Ring and Rabenseifner):
    On a bisection-congested fabric where Ring has lower per-byte cost `beta_ring < beta_rab`
    while Rabenseifner has fewer hops `h_rab < h_ring`, let `M*` satisfy exact crossover
    `(h_ring - h_rab) * alpha = M_star * (beta_rab - beta_ring)`. Then:
      (a) For `M < M_star`, Rabenseifner strictly beats Ring.
      (b) For `M_star < M`, Ring strictly beats Rabenseifner. -/
theorem ring_vs_rabenseifner_crossover_message_size
    (h_rab h_ring alpha beta_ring beta_rab M_star M : Nat)
    (hh : h_rab < h_ring) (hb : beta_ring < beta_rab)
    (hstar : (h_ring - h_rab) * alpha = M_star * (beta_rab - beta_ring)) :
    (M < M_star → h_rab * alpha + M * beta_rab < h_ring * alpha + M * beta_ring) ∧
    (M_star < M → h_ring * alpha + M * beta_ring < h_rab * alpha + M * beta_rab) := by
  have hdb : 0 < beta_rab - beta_ring := by omega
  have h1 : h_rab * alpha + (h_ring - h_rab) * alpha = h_ring * alpha := by
    rw [← Nat.add_mul]
    have : h_rab + (h_ring - h_rab) = h_ring := by omega
    rw [this]
  have h2 : M * beta_ring + M * (beta_rab - beta_ring) = M * beta_rab := by
    rw [← Nat.mul_add]
    have : beta_ring + (beta_rab - beta_ring) = beta_rab := by omega
    rw [this]
  constructor
  · intro hlt
    have hm : M * (beta_rab - beta_ring) < M_star * (beta_rab - beta_ring) :=
      Nat.mul_lt_mul_of_pos_right hlt hdb
    omega
  · intro hgt
    have hm : M_star * (beta_rab - beta_ring) < M * (beta_rab - beta_ring) :=
      Nat.mul_lt_mul_of_pos_right hgt hdb
    omega

/-- Theorem 11 (Naive Binary-Tree AllReduce Bandwidth Penalty vs Rabenseifner):
    Naive tree AllReduce sends `2 * k * M` bytes per rank (without recursive halving),
    strictly exceeding Rabenseifner's `2 * ((P - 1) / P) * M` bytes for every `k >= 2`,
    proved in exact cleared-denominator form: `2 * (2^k - 1) < 2 * k * 2^k`. -/
theorem naive_binary_tree_bandwidth_penalty (k : Nat) (hk : 2 ≤ k) :
    2 * (2 ^ k - 1) < 2 * k * 2 ^ k := by
  have hp : 0 < 2 ^ k := pow2_pos k
  have h2 : 2 ^ k ≤ k * 2 ^ k := Nat.le_mul_of_pos_left (2 ^ k) (by omega)
  have h3 : 2 * (2 ^ k) ≤ 2 * (k * 2 ^ k) := Nat.mul_le_mul_left 2 h2
  have h4 : 2 * (k * 2 ^ k) = 2 * k * 2 ^ k := by ac_rfl
  omega

/-- Theorem 12 (XOR Partner Matching Involution & Fixed-Point-Free Pairing):
    At each recursive halving/doubling stage `j`, pairing rank `r` with `r ^^^ (2 ^ j)`
    is an exact involution (`(r ^^^ m) ^^^ m = r`) with no self-loops (`r ^^^ m != r`). -/
theorem xor_partner_involution_and_distinct (r j : Nat) :
    (r ^^^ (2 ^ j)) ^^^ (2 ^ j) = r ∧ r ^^^ (2 ^ j) ≠ r := by
  have hm : 2 ^ j ≠ 0 := Nat.ne_of_gt (pow2_pos j)
  constructor
  · rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  · intro heq
    have h1 : (r ^^^ (2 ^ j)) ^^^ r = r ^^^ r := congrArg (· ^^^ r) heq
    rw [Nat.xor_self, Nat.xor_comm (r ^^^ (2 ^ j)) r, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] at h1
    exact hm h1

end RabenseifnerAllReduce
