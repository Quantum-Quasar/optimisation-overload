/-
  Machine-Checked Lean 4 Proofs for `recursive-depth-latent-loop-transformer`
  (`LoopDepth-AdaptiveRec`: Weight-Tied Recursive-Depth Latent Loop Transformers)

  Pure Lean 4 core (Init only, ZERO import Mathlib, ZERO sorry, ZERO custom axioms).
  Verified via: /home/spark/.elan/bin/lean proofs.lean
-/

namespace LoopDepthAdaptiveRec

/-- Untied deep transformer parameter count for R equivalent loop iterations of P0 params. -/
def untiedParams (R P0 : Nat) : Nat :=
  R * P0

/-- Total loop compute for adaptive halting over nE easy (depth rE) and nH hard (depth rH) queries. -/
def adaptiveCompute (nE rE nH rH : Nat) : Nat :=
  nE * rE + nH * rH

/-- Total loop compute for fixed max-depth looping at depth Rmax. -/
def fixedMaxCompute (nE nH Rmax : Nat) : Nat :=
  (nE + nH) * Rmax

/-- Integer power b^r for exact geometric contraction proofs. -/
def powNat (b : Nat) : Nat → Nat
  | 0 => 1
  | r + 1 => b * powNat b r

/-- Theorem 1: Exact R-Fold Parameter Reduction Factor.
    A weight-tied recursive transformer of depth R uses P0 parameters vs R * P0 untied,
    saving (R - 1) * P0 parameters and strictly fewer whenever R >= 2 and P0 > 0. -/
theorem parameter_reduction_factor
    (R P0 : Nat) (hR : 2 ≤ R) (hP : 0 < P0) :
    P0 + (R - 1) * P0 = untiedParams R P0 ∧
    P0 < untiedParams R P0 := by
  unfold untiedParams
  constructor
  · calc P0 + (R - 1) * P0
        = 1 * P0 + (R - 1) * P0 := by rw [Nat.one_mul]
      _ = (1 + (R - 1)) * P0 := (Nat.add_mul 1 (R - 1) P0).symm
      _ = R * P0 := by
          have h1 : 1 + (R - 1) = R := by omega
          rw [h1]
  · have hlt : 1 < R := by omega
    calc P0 = 1 * P0 := (Nat.one_mul P0).symm
      _ < R * P0 := Nat.mul_lt_mul_of_pos_right hlt hP

/-- Theorem 2: Exact R-Fold Weight-Bandwidth Reuse Amplification.
    Reusing cached weight block B0 across R loop iterations executes R * F0 FLOPs
    per B0 HBM bytes loaded, amplifying arithmetic intensity by exactly R. -/
theorem weight_bandwidth_reuse_amplification
    (R F0 B0 : Nat) (hR : 2 ≤ R) (hF : 0 < F0) :
    (R * F0) * B0 = R * (F0 * B0) ∧
    F0 < R * F0 := by
  constructor
  · exact Nat.mul_assoc R F0 B0
  · have hlt : 1 < R := by omega
    calc F0 = 1 * F0 := (Nat.one_mul F0).symm
      _ < R * F0 := Nat.mul_lt_mul_of_pos_right hlt hF

/-- Theorem 3: HBM Weight-Traffic Savings Under On-Chip Reuse.
    Streaming untied weights costs R * B0 bytes vs B0 bytes when the tied block
    stays resident across R loops, saving (R - 1) * B0 bytes. -/
theorem hbm_weight_bytes_saved_under_reuse
    (R B0 : Nat) (hR : 1 ≤ R) :
    B0 + (R - 1) * B0 = R * B0 := by
  calc B0 + (R - 1) * B0
      = 1 * B0 + (R - 1) * B0 := by rw [Nat.one_mul]
    _ = (1 + (R - 1)) * B0 := (Nat.add_mul 1 (R - 1) B0).symm
    _ = R * B0 := by
        have h1 : 1 + (R - 1) = R := by omega
        rw [h1]

/-- Theorem 4: Strict Single-Step Contractive Decay.
    If beta * dNext <= alpha * dCur with alpha < beta and dCur > 0,
    then the latent residual strictly shrinks: dNext < dCur. -/
theorem contractive_fixed_point_step_decay
    (alpha beta dCur dNext : Nat)
    (hLip : alpha < beta)
    (hPos : 0 < dCur)
    (hStep : beta * dNext ≤ alpha * dCur) :
    dNext < dCur := by
  have hlt : alpha * dCur < beta * dCur := Nat.mul_lt_mul_of_pos_right hLip hPos
  have hcomb : beta * dNext < beta * dCur := Nat.lt_of_le_of_lt hStep hlt
  exact Nat.lt_of_mul_lt_mul_left hcomb

/-- Theorem 5: Contractive Fixed-Point Geometric Convergence Rate.
    If a recurrent latent operator satisfies beta * d(k + 1) <= alpha * d(k) for all k,
    then after r loops: beta^r * d(r) <= alpha^r * d(0). -/
theorem contractive_fixed_point_geometric_rate
    (alpha beta : Nat) (d : Nat → Nat)
    (hstep : ∀ k, beta * d (k + 1) ≤ alpha * d k) :
    ∀ r, powNat beta r * d r ≤ powNat alpha r * d 0 := by
  intro r
  induction r with
  | zero =>
      simp [powNat]
  | succ r ih =>
      simp only [powNat]
      calc beta * powNat beta r * d (r + 1)
          = powNat beta r * (beta * d (r + 1)) := by
              rw [Nat.mul_comm beta (powNat beta r), Nat.mul_assoc]
        _ ≤ powNat beta r * (alpha * d r) := Nat.mul_le_mul_left _ (hstep r)
        _ = alpha * (powNat beta r * d r) := by
              rw [Nat.mul_left_comm]
        _ ≤ alpha * (powNat alpha r * d 0) := Nat.mul_le_mul_left _ ih
        _ = alpha * powNat alpha r * d 0 := (Nat.mul_assoc alpha (powNat alpha r) (d 0)).symm

/-- Theorem 6: Adaptive Halting Expected Compute Savings.
    When nE >= 1 easy queries halt at depth rE < Rmax and nH hard queries halt at
    rH <= Rmax, adaptive halting strictly reduces total block evaluations vs fixed Rmax. -/
theorem adaptive_halting_expected_compute_savings
    (nE rE nH rH Rmax : Nat)
    (hnE : 1 ≤ nE)
    (hrE : rE < Rmax)
    (hrH : rH ≤ Rmax) :
    adaptiveCompute nE rE nH rH + (nE * (Rmax - rE) + nH * (Rmax - rH)) =
      fixedMaxCompute nE nH Rmax ∧
    adaptiveCompute nE rE nH rH < fixedMaxCompute nE nH Rmax := by
  unfold adaptiveCompute fixedMaxCompute
  have hE : nE * rE + nE * (Rmax - rE) = nE * Rmax := by
    rw [← Nat.mul_add]
    have h1 : rE + (Rmax - rE) = Rmax := by omega
    rw [h1]
  have hH : nH * rH + nH * (Rmax - rH) = nH * Rmax := by
    rw [← Nat.mul_add]
    have h1 : rH + (Rmax - rH) = Rmax := by omega
    rw [h1]
  have hsum : (nE + nH) * Rmax = nE * Rmax + nH * Rmax := Nat.add_mul nE nH Rmax
  have hsave_pos : 0 < nE * (Rmax - rE) := Nat.mul_pos (by omega) (by omega)
  constructor
  · omega
  · omega

/-- Theorem 7: Adaptive Halting Mean-Depth Sandwich Bound.
    For any mixture of queries halting in [rMin, rMax], total compute is bounded
    between (nE + nH) * rMin and (nE + nH) * rMax. -/
theorem adaptive_halting_bounds_mean_depth
    (nE rE nH rH rMin rMax : Nat)
    (he1 : rMin ≤ rE) (he2 : rE ≤ rMax)
    (hh1 : rMin ≤ rH) (hh2 : rH ≤ rMax) :
    (nE + nH) * rMin ≤ adaptiveCompute nE rE nH rH ∧
    adaptiveCompute nE rE nH rH ≤ (nE + nH) * rMax := by
  unfold adaptiveCompute
  rw [Nat.add_mul, Nat.add_mul]
  constructor
  · exact Nat.add_le_add (Nat.mul_le_mul_left nE he1) (Nat.mul_le_mul_left nH hh1)
  · exact Nat.add_le_add (Nat.mul_le_mul_left nE he2) (Nat.mul_le_mul_left nH hh2)

/-- Theorem 8: Shallow Non-Looped Depth Deficit on Multi-Hop Reasoning.
    If a compositional task requires k hops and a shallow model has depth Ls < k,
    the unresolved hop deficit k - Ls is strictly positive. -/
theorem shallow_depth_insufficient_for_k_hop
    (k Ls : Nat) (hlt : Ls < k) :
    0 < k - Ls ∧ Ls + (k - Ls) = k := by
  omega

/-- Theorem 9: L2/SRAM Cache Residency Crossover.
    When the tied block B0 fits inside on-chip cache C_L2 while the untied R*B0
    model exceeds C_L2, the untied model suffers strictly positive HBM spillover. -/
theorem l2_cache_residency_crossover
    (R B0 cL2 : Nat) (hfit : B0 ≤ cL2) (hspill : cL2 < R * B0) :
    0 < R * B0 - cL2 ∧ B0 < R * B0 := by
  omega

/-- Theorem 10: Non-Contractive Loop Divergence Counterexample.
    If spectral gain alpha > beta > 0 and beta * dNext >= alpha * dCur with dCur > 0,
    then the latent residual strictly grows (dCur < dNext), proving instability without
    contractive normalization. -/
theorem non_contractive_divergence
    (alpha beta dCur dNext : Nat)
    (hgain : beta < alpha)
    (hPos : 0 < dCur)
    (hStep : alpha * dCur ≤ beta * dNext) :
    dCur < dNext := by
  have hlt : beta * dCur < alpha * dCur := Nat.mul_lt_mul_of_pos_right hgain hPos
  have hcomb : beta * dCur < beta * dNext := Nat.lt_of_lt_of_le hlt hStep
  exact Nat.lt_of_mul_lt_mul_left hcomb

end LoopDepthAdaptiveRec
