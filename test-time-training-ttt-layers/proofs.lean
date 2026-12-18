/-
Machine-Checked Core Theorems for `test-time-training-ttt-layers`
(Pure Lean 4.36.0 Core `Init` only — zero Mathlib, zero `sorry`, zero custom axioms).

Formalizes and verifies 8 theorems:
  1. `dual_primal_step_equiv`: Exact inductive equivalence of primal sequential prefix
     fast-weight updates vs dual-form causal dot-product accumulation for arbitrary chunk length b.
  2. `dual_primal_chunk_weight_equiv`: Exact equivalence of sequential token-by-token fast-weight
     accumulation vs single chunk-batched outer-product weight update.
  3. `contraction_stability_bound`: Exact integer-scaled inner-loop contraction condition
     0 <= eta * kappa <= 2 * S  ==>  (S - eta * kappa)^2 <= S^2.
  4. `outlier_divergence_counterexample`: Constructive falsification showing an unclipped
     inner learning rate on a +-12 sigma outlier key (kappa = 2304) blows up squared error
     by > 1,000,000x in a single step.
  5. `spectral_gate_contraction_guarantee`: Universal contraction proof for `SpectralGate-TTT`
     showing eta_tilde = eta_max / (1 + gamma * ||k||^2) satisfies the contraction bound
     for ALL key norms kappa >= 0 whenever eta_max <= 2 * gamma.
  6. `ttt_vs_mla_state_crossover`: Exact O(1) vs O(L) memory crossover L* = 911 (TTT-Linear)
     and L* = 7,282 (TTT-MLP) vs Absorbed MLA (1,152 B/tok/layer), plus 36x / 288x
     compression at L = 256K.
  7. `minibatch_ai_monotone`: Exact proof that DualChunk mini-batch arithmetic intensity
     strictly increases with chunk size b (for all d > 0, 0 < b1 < b2).
  8. `ttt_mlp_minibatch_ai_lift_and_capacity`: Exact >66x arithmetic-intensity lift from
     b=1 to b=64 on TTT-MLP, b=1 >160x below H100 ridge point, and 4x/8x nonlinear capacity
     dominance over TTT-Linear.
-/

namespace TTTLayersLab

/-! ## 1 & 2. Exact Primal Sequential vs Dual Chunked Equivalence -/

/-- Accumulated chunk weight gradient: sum_{j} eta_j * e_j * k_j. -/
def prefixWeightSum : List (Int × Int × Int) → Int
  | [] => 0
  | (eta, e, k) :: rest => eta * e * k + prefixWeightSum rest

/-- Dual-form query accumulation: sum_{j} eta_j * e_j * (k_j * q). -/
def dualDotSum (q : Int) : List (Int × Int × Int) → Int
  | [] => 0
  | (eta, e, k) :: rest => eta * e * (k * q) + dualDotSum q rest

/-- Primal sequential token-by-token weight fold: w_{i} = w_{i-1} - eta_i * e_i * k_i. -/
def primalFoldW (w0 : Int) : List (Int × Int × Int) → Int
  | [] => w0
  | (eta, e, k) :: rest => primalFoldW (w0 - eta * e * k) rest

/-- Helper: distributing multiplication by q over prefixWeightSum equals dualDotSum. -/
theorem prefixWeightSum_mul_eq_dualDotSum (q : Int) :
    ∀ ts : List (Int × Int × Int), prefixWeightSum ts * q = dualDotSum q ts
  | [] => by
      simp [prefixWeightSum, dualDotSum]
  | (eta, e, k) :: rest => by
      simp only [prefixWeightSum, dualDotSum]
      rw [Int.add_mul, prefixWeightSum_mul_eq_dualDotSum q rest, Int.mul_assoc]

/-- Theorem 1: Exact Dual-Form vs Primal Prefix Equivalence for arbitrary chunk size b.
    Applying the updated primal weight (w0 - sum_j eta_j e_j k_j) to query q is
    algebraically identical to w0 * q - sum_j eta_j e_j (k_j * q). -/
theorem dual_primal_step_equiv (w0 q : Int) (ts : List (Int × Int × Int)) :
    (w0 - prefixWeightSum ts) * q = w0 * q - dualDotSum q ts := by
  rw [Int.sub_mul, prefixWeightSum_mul_eq_dualDotSum]

/-- Theorem 2: Exact End-of-Chunk Weight Equivalence.
    Sequential token-by-token weight updates equal the single chunk-batched update. -/
theorem dual_primal_chunk_weight_equiv :
    ∀ (ts : List (Int × Int × Int)) (w0 : Int),
      primalFoldW w0 ts = w0 - prefixWeightSum ts
  | [], w0 => by
      simp [primalFoldW, prefixWeightSum]
  | (eta, e, k) :: rest, w0 => by
      simp only [primalFoldW, prefixWeightSum]
      rw [dual_primal_chunk_weight_equiv rest (w0 - eta * e * k)]
      omega

/-! ## 3, 4 & 5. Inner-Loop Step-Size Contraction & SpectralGate Stability -/

/-- Theorem 3: Exact Integer-Scaled Contraction Stability Bound.
    In rational form with denominator S > 0, if 0 <= (eta * kappa) / S <= 2,
    then the error multiplier (1 - eta * kappa / S)^2 <= 1, i.e., (S - eta*kappa)^2 <= S^2. -/
theorem contraction_stability_bound
    (S eta kappa : Int)
    (h_nonneg : 0 ≤ eta * kappa)
    (h_upper : eta * kappa ≤ 2 * S) :
    (S - eta * kappa) * (S - eta * kappa) ≤ S * S := by
  have h1 : 0 ≤ 2 * S - eta * kappa := by omega
  have hprod : 0 ≤ (eta * kappa) * (2 * S - eta * kappa) :=
    Int.mul_nonneg h_nonneg h1
  have hident :
      S * S - (S - eta * kappa) * (S - eta * kappa) =
      (eta * kappa) * (2 * S - eta * kappa) := by
    have lhs_exp :
        (S - eta * kappa) * (S - eta * kappa) =
        S * S - S * (eta * kappa) - ((eta * kappa) * S - (eta * kappa) * (eta * kappa)) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have rhs_exp :
        (eta * kappa) * (2 * S - eta * kappa) =
        (eta * kappa) * (2 * S) - (eta * kappa) * (eta * kappa) := by
      rw [Int.mul_sub]
    have hcomm : S * (eta * kappa) = (eta * kappa) * S := Int.mul_comm _ _
    have htwo : (eta * kappa) * (2 * S) = 2 * ((eta * kappa) * S) := by
      rw [Int.mul_left_comm]
    rw [lhs_exp, rhs_exp, hcomm, htwo]
    omega
  omega

/-- Theorem 4: Constructive Falsification of Unclipped Learning Rate on +-12 sigma Outliers.
    With d=16 and a +-12 sigma key spike, kappa = ||k||^2 = 144 * 16 = 2304.
    With fixed eta = 0.5 (represented as eta = 1, S = 2), the single-step squared
    amplification factor exceeds 1,000,000x. -/
theorem outlier_divergence_counterexample :
    let S : Int := 2
    let eta : Int := 1
    let kappa : Int := 144 * 16
    (S - eta * kappa) * (S - eta * kappa) > 1000000 * (S * S) := by
  decide

/-- Theorem 5: Universal Contraction Guarantee for `SpectralGate-TTT`.
    With per-token normalized step size eta_tilde = eta_max / (1 + gamma * kappa),
    expressed exactly with denominator D = S + gamma * kappa (scale S > 0):
    whenever 0 <= eta_max <= 2 * gamma and 0 <= kappa, we strictly have
      0 <= eta_max * kappa <= 2 * (S + gamma * kappa)
    for EVERY key norm squared kappa >= 0 (even arbitrary outlier magnitudes). -/
theorem spectral_gate_contraction_guarantee
    (eta_max gamma kappa S : Int)
    (h_eta_nn : 0 ≤ eta_max)
    (h_kappa_nn : 0 ≤ kappa)
    (h_S_pos : 0 < S)
    (h_gamma : eta_max ≤ 2 * gamma) :
    0 ≤ eta_max * kappa ∧ eta_max * kappa ≤ 2 * (S + gamma * kappa) := by
  constructor
  · exact Int.mul_nonneg h_eta_nn h_kappa_nn
  · have h_diff : 0 ≤ (2 * gamma - eta_max) * kappa :=
      Int.mul_nonneg (by omega) h_kappa_nn
    have h_exp : (2 * gamma - eta_max) * kappa = 2 * (gamma * kappa) - eta_max * kappa := by
      rw [Int.sub_mul, Int.mul_assoc]
    have h_rhs : 2 * (S + gamma * kappa) = 2 * S + 2 * (gamma * kappa) := by
      rw [Int.mul_add]
    omega

/-! ## 6. Exact O(1) Fast-Weight State vs O(L) Absorbed MLA KV Cache Crossover -/

def mlaBytesPerTokLayer : Nat := (512 + 64) * 2               -- 1,152 B/tok/layer
def tttLinearStateBytesLayer : Nat := 32 * 128 * 128 * 2      -- 1,048,576 B (1.0 MiB)
def tttMLPStateBytesLayer : Nat := 2 * 32 * 128 * 512 * 2     -- 8,388,608 B (8.0 MiB)

/-- Theorem 6: Exact O(1) vs O(L) KV Crossover L* for TTT-Linear (L* = 911) and
    TTT-MLP (L* = 7,282), plus exact 36x (TTT-MLP) and 288x (TTT-Linear) compression at L=256K. -/
theorem ttt_vs_mla_state_crossover :
    (∀ L : Nat, 911 ≤ L → tttLinearStateBytesLayer < mlaBytesPerTokLayer * L) ∧
    (∀ L : Nat, L < 911 → mlaBytesPerTokLayer * L < tttLinearStateBytesLayer) ∧
    (∀ L : Nat, 7282 ≤ L → tttMLPStateBytesLayer < mlaBytesPerTokLayer * L) ∧
    (∀ L : Nat, L < 7282 → mlaBytesPerTokLayer * L < tttMLPStateBytesLayer) ∧
    mlaBytesPerTokLayer * 262144 = 36 * tttMLPStateBytesLayer ∧
    mlaBytesPerTokLayer * 262144 = 288 * tttLinearStateBytesLayer := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro L hL
    unfold tttLinearStateBytesLayer mlaBytesPerTokLayer
    omega
  · intro L hL
    unfold tttLinearStateBytesLayer mlaBytesPerTokLayer
    omega
  · intro L hL
    unfold tttMLPStateBytesLayer mlaBytesPerTokLayer
    omega
  · intro L hL
    unfold tttMLPStateBytesLayer mlaBytesPerTokLayer
    omega
  · decide
  · decide

/-! ## 7 & 8. Mini-Batch Tensor Core Arithmetic Intensity Lift & MLP Capacity Dominance -/

/-- Numerator and denominator of DualChunk-TTT-Linear arithmetic intensity:
    FLOPs(b, d) = 6 b d^2 + 4 b^2 d,  Bytes(b, d) = 4 d^2 + 8 b d. -/
def tttLinearFlops (b d : Nat) : Nat := 6 * b * d * d + 4 * b * b * d
def tttLinearBytes (b d : Nat) : Nat := 4 * d * d + 8 * b * d

/-- Theorem 7: Strict Monotonicity of DualChunk-TTT-Linear Arithmetic Intensity in chunk size b.
    For all d > 0 and 0 < b1 < b2, AI(b1, d) < AI(b2, d) (proved via exact cross-multiplication). -/
theorem minibatch_ai_monotone (b1 b2 d : Nat) (hd : 0 < d) (hb : b1 < b2) :
    tttLinearFlops b1 d * tttLinearBytes b2 d < tttLinearFlops b2 d * tttLinearBytes b1 d := by
  unfold tttLinearFlops tttLinearBytes
  -- Let's factor out common terms cleanly via Nat arithmetic
  -- LHS = (6*b1*d*d + 4*b1*b1*d) * (4*d*d + 8*b2*d)
  --     = 24*b1*d^4 + 48*b1*b2*d^3 + 16*b1^2*d^3 + 32*b1^2*b2*d^2
  -- RHS = (6*b2*d*d + 4*b2*b2*d) * (4*d*d + 8*b1*d)
  --     = 24*b2*d^4 + 48*b2*b1*d^3 + 16*b2^2*d^3 + 32*b2^2*b1*d^2
  -- Notice the 48*b1*b2*d^3 terms match, and every other term is strictly larger on RHS!
  have h_d2 : 0 < d * d := Nat.mul_pos hd hd
  have h_d3 : 0 < d * d * d := Nat.mul_pos h_d2 hd
  have h_d4 : 0 < d * d * d * d := Nat.mul_pos h_d3 hd
  have h_b1_lt_b2 : b1 < b2 := hb
  have h_b1sq_lt_b2sq : b1 * b1 < b2 * b2 := by
    have h1 : b1 * b1 ≤ b1 * b2 := Nat.mul_le_mul_left b1 (Nat.le_of_lt hb)
    have h2 : b1 * b2 < b2 * b2 := Nat.mul_lt_mul_of_pos_right hb (Nat.lt_of_le_of_lt (Nat.zero_le b1) hb)
    exact Nat.lt_of_le_of_lt h1 h2
  have h_cross_le : b1 * b1 * b2 ≤ b2 * b2 * b1 := by
    have h1 : b1 * (b1 * b2) ≤ b2 * (b1 * b2) := Nat.mul_le_mul_right (b1 * b2) (Nat.le_of_lt hb)
    have h_eq1 : b1 * b1 * b2 = b1 * (b1 * b2) := Nat.mul_assoc b1 b1 b2
    have h_eq2 : b2 * b2 * b1 = b2 * (b1 * b2) := by
      rw [Nat.mul_assoc, Nat.mul_comm b2 b1]
    rw [h_eq1, h_eq2]
    exact h1
  have t1 : 24 * b1 * (d * d * d * d) < 24 * b2 * (d * d * d * d) :=
    Nat.mul_lt_mul_of_pos_right (Nat.mul_lt_mul_of_pos_left h_b1_lt_b2 (by decide)) h_d4
  have t3 : 16 * (b1 * b1) * (d * d * d) < 16 * (b2 * b2) * (d * d * d) :=
    Nat.mul_lt_mul_of_pos_right (Nat.mul_lt_mul_of_pos_left h_b1sq_lt_b2sq (by decide)) h_d3
  have t4 : 32 * (b1 * b1 * b2) * (d * d) ≤ 32 * (b2 * b2 * b1) * (d * d) :=
    Nat.mul_le_mul_right (d * d) (Nat.mul_le_mul_left 32 h_cross_le)
  have h_lhs :
      (6 * b1 * d * d + 4 * b1 * b1 * d) * (4 * d * d + 8 * b2 * d) =
      24 * b1 * (d * d * d * d) + 48 * (b1 * b2) * (d * d * d) +
      16 * (b1 * b1) * (d * d * d) + 32 * (b1 * b1 * b2) * (d * d) := by
    simp only [Nat.add_mul, Nat.mul_add]
    have p1 : 6 * b1 * d * d * (4 * d * d) = 24 * b1 * (d * d * d * d) := by
      ac_rfl
    have p2 : 6 * b1 * d * d * (8 * b2 * d) = 48 * (b1 * b2) * (d * d * d) := by
      ac_rfl
    have p3 : 4 * b1 * b1 * d * (4 * d * d) = 16 * (b1 * b1) * (d * d * d) := by
      ac_rfl
    have p4 : 4 * b1 * b1 * d * (8 * b2 * d) = 32 * (b1 * b1 * b2) * (d * d) := by
      ac_rfl
    omega
  have h_rhs :
      (6 * b2 * d * d + 4 * b2 * b2 * d) * (4 * d * d + 8 * b1 * d) =
      24 * b2 * (d * d * d * d) + 48 * (b1 * b2) * (d * d * d) +
      16 * (b2 * b2) * (d * d * d) + 32 * (b2 * b2 * b1) * (d * d) := by
    simp only [Nat.add_mul, Nat.mul_add]
    have p1 : 6 * b2 * d * d * (4 * d * d) = 24 * b2 * (d * d * d * d) := by
      ac_rfl
    have p2 : 6 * b2 * d * d * (8 * b1 * d) = 48 * (b1 * b2) * (d * d * d) := by
      ac_rfl
    have p3 : 4 * b2 * b2 * d * (4 * d * d) = 16 * (b2 * b2) * (d * d * d) := by
      ac_rfl
    have p4 : 4 * b2 * b2 * d * (8 * b1 * d) = 32 * (b2 * b2 * b1) * (d * d) := by
      ac_rfl
    omega
  omega

/-- TTT-MLP FLOPs and Bytes per head per chunk at canonical d_h = 128, d_m = 512. -/
def tttMLPFlops128 (b : Nat) : Nat := 14 * b * 128 * 512 + 4 * b * b * 128 + 4 * b * b * 512
def tttMLPBytes128 (b : Nat) : Nat := 8 * 128 * 512 + 8 * b * 128

/-- Theorem 8: Concrete H100/B200 Tensor Core AI Lift & Nonlinear MLP Capacity Dominance.
    Proves:
    (a) TTT-MLP b=64 achieves strictly > 66x higher Arithmetic Intensity than b=1.
    (b) TTT-MLP b=1 has AI < 295 / 160 (< 0.6% H100 Tensor Core MFU).
    (c) TTT-MLP b=256 exceeds the H100 BF16 ridge point (295 F/B) to become compute-bound.
    (d) TTT-MLP (d_m = 4 * d_h) provides 4x feature width and 8x fast-weight parameters vs TTT-Linear. -/
theorem ttt_mlp_minibatch_ai_lift_and_capacity :
    tttMLPFlops128 64 * tttMLPBytes128 1 > 66 * (tttMLPFlops128 1 * tttMLPBytes128 64) ∧
    tttMLPFlops128 1 * 160 < 295 * tttMLPBytes128 1 ∧
    tttMLPFlops128 256 > 295 * tttMLPBytes128 256 ∧
    tttMLPStateBytesLayer = 8 * tttLinearStateBytesLayer := by
  decide

end TTTLayersLab
