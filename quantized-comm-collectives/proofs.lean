/-
  proofs.lean — Machine-Checked Lean 4.36.0 Core Proofs for `quantized-comm-collectives/` (Wave 11 / Loop 7).
  Pure Lean 4 core (no external Mathlib dependencies, zero `sorry`, zero custom axioms).

  Formalizes and machine-checks five core theorems of quantized collective communication:
    1. Theorem 1 (`ef_sum_conservation_step` & `ef_sum_conservation_T`):
       Exact telescoping error-feedback sum conservation across T steps:
       sum_{t < T} q(t) + e(T) = sum_{t < T} g(t).
    2. Theorem 2 (`ring_hop_error_dominates_single_quant` & `ring_hop_error_at_least_31x`):
       Ring hop-by-hop (P - 1) sequential re-quantization variance vs. O(1) single-quantization
       hierarchical reduction (HR-EF-AllReduce), including the >= 31x blowup at P >= 32.
    3. Theorem 3 (`ring_vs_sharp_volume_ratio` & `ring_volume_below_2x_sharp`):
       Exact Ring vs. SHARP total communication volume: 2(P - 1)M vs. P * M
       (per-rank ratio 2(P - 1)/P vs. 1), strict dominance for P >= 3, and < 2x ceiling.
    4. Theorem 4 (`latency_crossover_slowdown_iff` & `latency_crossover_speedup_iff`):
       Exact latency-bound message-size crossover M* where quant/dequant + Hadamard
       overhead Delta_alpha_q equals wire-time savings M * (b_base - b_quant).
    5. Theorem 5 (`asym_a2a_strict_pareto_dominance`):
       Asymmetric MoE All-to-All (low-bit Dispatch + high-bit Combine) strictly beats
       reversed asymmetry at identical bit budget whenever Combine sensitivity w_c > w_d.
-/

namespace QuantizedCommCollectives

-- ============================================================================
-- Theorem 1: Exact Error-Feedback Sum Conservation Across T Steps
-- ============================================================================

/-- Recursive error-feedback residual state after `t` steps:
    `e(0) = 0`, `e(t + 1) = (g(t) + e(t)) - q(t)`. -/
def efResidual (g q : Nat → Int) : Nat → Int
  | 0 => 0
  | t + 1 => (g t + efResidual g q t) - q t

/-- Prefix sum `sum_{k=0}^{t-1} f(k)`. -/
def prefixSum (f : Nat → Int) : Nat → Int
  | 0 => 0
  | t + 1 => prefixSum f t + f t

/-- Single-step error-feedback conservation identity:
    `q(t) + e(t + 1) = g(t) + e(t)`. -/
theorem ef_sum_conservation_step (g q : Nat → Int) (t : Nat) :
    q t + efResidual g q (t + 1) = g t + efResidual g q t := by
  simp only [efResidual]
  omega

/-- Exact T-step telescoping error-feedback sum conservation:
    For any gradient stream `g` and quantized output stream `q`,
    `sum_{t < T} q(t) + e(T) = sum_{t < T} g(t)`. -/
theorem ef_sum_conservation_T (g q : Nat → Int) (T : Nat) :
    prefixSum q T + efResidual g q T = prefixSum g T := by
  induction T with
  | zero =>
    simp [prefixSum, efResidual]
  | succ t ih =>
    simp only [prefixSum, efResidual]
    omega

-- ============================================================================
-- Theorem 2: Ring Hop-by-Hop Error Accumulation vs. Single-Quantization HR-EF
-- ============================================================================

/-- In a P-rank Ring with per-hop quantization variance `sigma2 > 0`,
    `(P - 1)` sequential re-quantization hops accumulate variance `(P - 1) * sigma2`,
    which strictly exceeds single-quantization hierarchical variance `1 * sigma2`
    for all `P >= 3`. -/
theorem ring_hop_error_dominates_single_quant
    (P sigma2 : Nat) (hP : P ≥ 3) (hS : sigma2 > 0) :
    (P - 1) * sigma2 > 1 * sigma2 := by
  have hlt : 1 < P - 1 := by omega
  exact Nat.mul_lt_mul_of_pos_right hlt hS

/-- At `P >= 32` ranks, naive hop-by-hop re-quantized Ring accumulates at least `31x`
    the quantization variance of single-quantization hierarchical reduction (`HR-EF-AllReduce`). -/
theorem ring_hop_error_at_least_31x
    (P sigma2 : Nat) (hP : P ≥ 32) :
    (P - 1) * sigma2 ≥ 31 * sigma2 := by
  have hle : 31 ≤ P - 1 := by omega
  exact Nat.mul_le_mul_right sigma2 hle

-- ============================================================================
-- Theorem 3: Exact Ring vs. SHARP Communication Volume Ratio
-- ============================================================================

/-- Total communication volume across P ranks for message size `M > 0`:
    Ring transfers `2 * (P - 1) * M` bytes (per-rank `2(P-1)/P * M`),
    whereas SHARP in-network reduction transfers `P * M` bytes (per-rank `1 * M`).
    For `P >= 2`, `V_ring >= V_sharp`; for `P >= 3`, `V_ring > V_sharp`. -/
theorem ring_vs_sharp_volume_ratio
    (P M : Nat) (hP : P ≥ 3) (hM : M > 0) :
    2 * (P - 1) * M > P * M := by
  have hlt : P < 2 * (P - 1) := by omega
  exact Nat.mul_lt_mul_of_pos_right hlt hM

/-- Ring total volume `2 * (P - 1) * M` is strictly bounded above by `2 * P * M`
    (asymptotic `2x` SHARP volume ceiling as `P -> inf`). -/
theorem ring_volume_below_2x_sharp
    (P M : Nat) (hP : P ≥ 1) (hM : M > 0) :
    2 * (P - 1) * M < 2 * P * M := by
  have hlt : 2 * (P - 1) < 2 * P := by omega
  exact Nat.mul_lt_mul_of_pos_right hlt hM

-- ============================================================================
-- Theorem 4: Latency-Bound Message-Size Crossover M* (Tiny-Message Slowdown)
-- ============================================================================

/-- Exact latency-bound crossover criterion (division-free):
    Let `T_base(M) = alpha0 + M * b_base` and
    `T_quant(M) = alpha0 + delta_alpha_q + M * b_quant` with `b_base >= b_quant`.
    Quantized collective is strictly SLOWER (`T_quant > T_base`) iff
    `M * (b_base - b_quant) < delta_alpha_q` (i.e., `M < M*`). -/
theorem latency_crossover_slowdown_iff
    (alpha0 delta_alpha_q M b_base b_quant : Nat) (hb : b_base ≥ b_quant) :
    alpha0 + delta_alpha_q + M * b_quant > alpha0 + M * b_base ↔
      M * (b_base - b_quant) < delta_alpha_q := by
  have hmul : M * (b_base - b_quant) = M * b_base - M * b_quant :=
    Nat.mul_sub_left_distrib M b_base b_quant
  have hle : M * b_quant ≤ M * b_base := Nat.mul_le_mul_left M hb
  rw [hmul]
  omega

/-- Exact bandwidth-bound speedup criterion:
    Quantized collective is strictly FASTER (`T_quant < T_base`) iff
    `M * (b_base - b_quant) > delta_alpha_q` (i.e., `M > M*`). -/
theorem latency_crossover_speedup_iff
    (alpha0 delta_alpha_q M b_base b_quant : Nat) (hb : b_base ≥ b_quant) :
    alpha0 + delta_alpha_q + M * b_quant < alpha0 + M * b_base ↔
      M * (b_base - b_quant) > delta_alpha_q := by
  have hmul : M * (b_base - b_quant) = M * b_base - M * b_quant :=
    Nat.mul_sub_left_distrib M b_base b_quant
  have hle : M * b_quant ≤ M * b_base := Nat.mul_le_mul_left M hb
  rw [hmul]
  omega

-- ============================================================================
-- Theorem 5: Asymmetric MoE All-to-All (`Asym-Q-A2A`) Strict Pareto Dominance
-- ============================================================================

/-- When Combine sensitivity `w_c` exceeds Dispatch sensitivity `w_d` (`w_c > w_d`)
    and low-precision distortion `d_lo` exceeds high-precision distortion `d_hi` (`d_lo > d_hi`),
    Asymmetric `(low-bit Dispatch, high-bit Combine)` has STRICTLY LOWER total distortion
    than Reversed Asymmetric `(high-bit Dispatch, low-bit Combine)` at the exact same
    communication bit budget `b_lo + b_hi`:
      `w_d * d_lo + w_c * d_hi < w_d * d_hi + w_c * d_lo`. -/
theorem asym_a2a_strict_pareto_dominance
    (w_d w_c d_hi d_lo : Nat) (hw : w_c > w_d) (hd : d_lo > d_hi) :
    w_d * d_lo + w_c * d_hi < w_d * d_hi + w_c * d_lo := by
  have hdw : w_c - w_d > 0 := by omega
  have hdd : d_lo - d_hi > 0 := by omega
  have hprod : (w_c - w_d) * (d_lo - d_hi) > 0 := Nat.mul_pos hdw hdd
  have h1 : (w_c - w_d) * (d_lo - d_hi) = w_c * (d_lo - d_hi) - w_d * (d_lo - d_hi) :=
    Nat.mul_sub_right_distrib w_c w_d (d_lo - d_hi)
  have h2 : w_c * (d_lo - d_hi) = w_c * d_lo - w_c * d_hi :=
    Nat.mul_sub_left_distrib w_c d_lo d_hi
  have h3 : w_d * (d_lo - d_hi) = w_d * d_lo - w_d * d_hi :=
    Nat.mul_sub_left_distrib w_d d_lo d_hi
  have hc_le : w_c * d_hi ≤ w_c * d_lo := Nat.mul_le_mul_left w_c (by omega)
  have hd_le : w_d * d_hi ≤ w_d * d_lo := Nat.mul_le_mul_left w_d (by omega)
  rw [h1, h2, h3] at hprod
  omega

/-- Bit-budget identity: `Asym-Q-A2A` (`b_lo + b_hi`) strictly saves bits over symmetric
    high-precision (`b_hi + b_hi`) whenever `b_lo < b_hi`. -/
theorem asym_a2a_strict_bit_saving
    (b_lo b_hi : Nat) (hb : b_lo < b_hi) :
    b_lo + b_hi < b_hi + b_hi := by
  omega

end QuantizedCommCollectives
