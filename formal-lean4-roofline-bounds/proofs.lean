/-!
# Formal Proofs: Roofline Arithmetic-Intensity & Communication-Bound Laws
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace FormalLean4RooflineBounds

/-- Classical 2-roof attainable performance: `min pPeak (intensity * bw)`. -/
def attainablePerf (pPeak intensity bw : Nat) : Nat :=
  min pPeak (intensity * bw)

/-- 3-roof overlapped execution time lower bound: `max tComp (max tMem tComm)`. -/
def threeRoofTime (tComp tMem tComm : Nat) : Nat :=
  max tComp (max tMem tComm)

/-- Serial (non-overlapped) 3-stage execution time: `tComp + tMem + tComm`. -/
def serialThreeStageTime (tComp tMem tComm : Nat) : Nat :=
  tComp + tMem + tComm

/-- Theorem 1: Roofline attainable performance never exceeds peak compute `pPeak`. -/
theorem roofline_le_peak_compute (pPeak intensity bw : Nat) :
    attainablePerf pPeak intensity bw ≤ pPeak := by
  unfold attainablePerf
  exact Nat.min_le_left pPeak (intensity * bw)

/-- Theorem 2: Roofline attainable performance never exceeds the memory-bandwidth roof `I * B`. -/
theorem roofline_le_memory_roof (pPeak intensity bw : Nat) :
    attainablePerf pPeak intensity bw ≤ intensity * bw := by
  unfold attainablePerf
  exact Nat.min_le_right pPeak (intensity * bw)

/-- Theorem 3: Exact Division-Free Memory-Bound Ridge Criterion —
    `W * B <= Q * P` iff the memory-roof performance is at most peak compute (scaled by `Q`). -/
theorem ridge_point_memory_bound_exact (W Q P B : Nat) (h : W * B ≤ Q * P) :
    min (Q * P) (W * B) = W * B := by
  omega

/-- Theorem 4: Exact Division-Free Compute-Bound Ridge Criterion —
    `Q * P <= W * B` iff peak compute is the binding roof (scaled by `Q`). -/
theorem ridge_point_compute_bound_exact (W Q P B : Nat) (h : Q * P ≤ W * B) :
    min (Q * P) (W * B) = Q * P := by
  omega

/-- Theorem 5: 3-Roof Lower Bound Dominates Compute, Memory, and Communication Times Individually. -/
theorem three_roof_lower_bound_dominates_each (tComp tMem tComm : Nat) :
    tComp ≤ threeRoofTime tComp tMem tComm ∧
    tMem ≤ threeRoofTime tComp tMem tComm ∧
    tComm ≤ threeRoofTime tComp tMem tComm := by
  unfold threeRoofTime
  omega

/-- Theorem 6: 2-Roof Overlap Speedup Ceiling — overlapping compute and memory can reduce
    serial time by at most 2x: `tComp + tMem <= 2 * max tComp tMem`. -/
theorem overlap_speedup_ceiling_2roof (tComp tMem : Nat) :
    tComp + tMem ≤ 2 * max tComp tMem := by
  omega

/-- Theorem 7: 3-Roof Overlap Speedup Ceiling — overlapping compute, memory, and communication
    can reduce serial time by at most 3x: `tComp + tMem + tComm <= 3 * threeRoofTime`. -/
theorem overlap_speedup_ceiling_3roof (tComp tMem tComm : Nat) :
    serialThreeStageTime tComp tMem tComm ≤ 3 * threeRoofTime tComp tMem tComm := by
  unfold serialThreeStageTime threeRoofTime
  omega

/-- Theorem 8: Tightness of 3-Roof Overlap Ceiling — a perfectly balanced kernel
    (`tComp = tMem = tComm = T`) achieves exact 3x serial-to-overlapped ratio. -/
theorem balanced_triple_achieves_3x_overlap_gain (T : Nat) :
    serialThreeStageTime T T T = 3 * threeRoofTime T T T := by
  unfold serialThreeStageTime threeRoofTime
  omega

/-- Theorem 9: Communication-Hiding Sufficiency — when `tComm <= tComp`, communication
    is completely hidden behind compute (`max tComp tComm = tComp`). -/
theorem comm_hidden_when_le_compute (tComp tComm : Nat) (h : tComm ≤ tComp) :
    max tComp tComm = tComp := by
  omega

/-- Theorem 10: Communication-Bound Dominance — when `tComm` strictly exceeds both
    `tComp` and `tMem`, the 3-roof lower bound equals `tComm`. -/
theorem comm_bound_when_exceeds_compute_and_mem (tComp tMem tComm : Nat)
    (h1 : tComp < tComm) (h2 : tMem < tComm) :
    threeRoofTime tComp tMem tComm = tComm := by
  unfold threeRoofTime
  omega

/-- Theorem 11: Batch Scaling Strictly Increases Arithmetic Intensity Numerator —
    scaling FLOPs `W > 0` by batch `b >= 2` at fixed weight reads strictly raises `b * W > W`. -/
theorem batch_scaling_raises_intensity_num (b W : Nat) (hb : 2 ≤ b) (hW : 0 < W) :
    W < b * W := by
  have h1 : 1 * W < b * W := Nat.mul_lt_mul_of_pos_right (by omega) hW
  simpa [Nat.one_mul] using h1

/-- Theorem 12: Zero Communication Reduces 3-Roof Model to Classical 2-Roof Model. -/
theorem zero_comm_reduces_3roof_to_2roof (tComp tMem : Nat) :
    threeRoofTime tComp tMem 0 = max tComp tMem := by
  unfold threeRoofTime
  omega

end FormalLean4RooflineBounds
