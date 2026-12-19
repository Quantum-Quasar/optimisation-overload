/-
  Machine-Checked Lean 4 Proofs for `fused-rmsnorm-rope-swiglu-bandwidth`
  (`FuseBound-ElemOps`: Operator Fusion Bandwidth & Register-Spill Thresholds)

  Pure Lean 4 core (Init only, ZERO import Mathlib, ZERO sorry, ZERO custom axioms).
  Verified via: /home/spark/.elan/bin/lean proofs.lean
-/

namespace FuseBoundElemOps

/-- Number of spilled registers per thread when required registers R exceed cap R_cap. -/
def spillRegs (R R_cap : Nat) : Nat :=
  R - R_cap

/-- Total HBM bytes for `passes` full-tensor passes of `elemBytes` bytes each. -/
def hbmBytes (passes elemBytes : Nat) : Nat :=
  passes * elemBytes

/-- Total effective memory traffic with spill penalty: base fused traffic + spill bytes. -/
def effectiveTraffic (fusedBytes spillBytes : Nat) : Nat :=
  fusedBytes + spillBytes

/-- Roofline step time: max(computeTime, memoryTime). -/
def rooflineTime (tComp tMem : Nat) : Nat :=
  Nat.max tComp tMem

/-- Theorem 1: Vertical Fusion Eliminates Two Tensor Passes Per Fused Edge.
    Fusing `e` intermediate tensor edges eliminates `e` writes and `e` reads (`2 * e` passes),
    strictly reducing total HBM bytes whenever `e >= 1`, `2 * e <= p0`, and `elemBytes > 0`. -/
theorem vertical_fusion_eliminates_two_passes
    (p0 e elemBytes : Nat) (he : 1 ≤ e) (hbound : 2 * e ≤ p0) (hb : 0 < elemBytes) :
    hbmBytes (p0 - 2 * e) elemBytes + hbmBytes (2 * e) elemBytes = hbmBytes p0 elemBytes ∧
    hbmBytes (p0 - 2 * e) elemBytes < hbmBytes p0 elemBytes := by
  unfold hbmBytes
  constructor
  · rw [← Nat.add_mul]
    have hsub : p0 - 2 * e + 2 * e = p0 := Nat.sub_add_cancel hbound
    rw [hsub]
  · have hlt : p0 - 2 * e < p0 := by omega
    exact Nat.mul_lt_mul_of_pos_right hlt hb

/-- Theorem 2: Exact HBM Byte-Traffic Reduction Ratio Identity.
    For unfused traffic `B_u = p_u * E` and fused traffic `B_f = p_f * E`,
    the cross-multiplied reduction ratio is exact and independent of tensor size `E`:
    `B_u * p_f = B_f * p_u`. -/
theorem hbm_traffic_reduction_ratio (p_u p_f elemBytes : Nat) :
    hbmBytes p_u elemBytes * p_f = hbmBytes p_f elemBytes * p_u := by
  unfold hbmBytes
  calc p_u * elemBytes * p_f
      = p_u * (elemBytes * p_f) := Nat.mul_assoc p_u elemBytes p_f
    _ = p_u * (p_f * elemBytes) := by rw [Nat.mul_comm elemBytes p_f]
    _ = (p_u * p_f) * elemBytes := (Nat.mul_assoc p_u p_f elemBytes).symm
    _ = (p_f * p_u) * elemBytes := by rw [Nat.mul_comm p_u p_f]
    _ = p_f * (p_u * elemBytes) := Nat.mul_assoc p_f p_u elemBytes
    _ = p_f * (elemBytes * p_u) := by rw [Nat.mul_comm p_u elemBytes]
    _ = p_f * elemBytes * p_u := (Nat.mul_assoc p_f elemBytes p_u).symm

/-- Theorem 3: Memory-Bound Roofline Speedup Identity.
    In the memory-bound regime where execution time scales linearly with HBM bytes
    (`tU = B_u * invBW`, `tF = B_f * invBW`), the speedup ratio equals the exact
    byte-traffic ratio: `tU * B_f = tF * B_u`, and `B_f < B_u` implies `tF < tU`
    for any positive `invBW`. -/
theorem memory_bound_speedup_identity
    (bU bF invBW : Nat) (hbw : 0 < invBW) (hlt : bF < bU) :
    (bU * invBW) * bF = (bF * invBW) * bU ∧
    bF * invBW < bU * invBW := by
  constructor
  · calc bU * invBW * bF
        = bU * (invBW * bF) := Nat.mul_assoc bU invBW bF
      _ = bU * (bF * invBW) := by rw [Nat.mul_comm invBW bF]
      _ = (bU * bF) * invBW := (Nat.mul_assoc bU bF invBW).symm
      _ = (bF * bU) * invBW := by rw [Nat.mul_comm bU bF]
      _ = bF * (bU * invBW) := Nat.mul_assoc bF bU invBW
      _ = bF * (invBW * bU) := by rw [Nat.mul_comm bU invBW]
      _ = bF * invBW * bU := (Nat.mul_assoc bF invBW bU).symm
  · exact Nat.mul_lt_mul_of_pos_right hlt hbw

/-- Theorem 4: Register-File Occupancy Threshold (`R <= R_max`).
    Given an SM register file of size `R_file` with `T_active * R_max <= R_file`:
    (a) If `R <= R_max`, all `T_active` threads fit without occupancy loss (`T_active * R <= R_file`).
    (b) If `R > R_max` and `T_active * R_max = R_file` (tight budget) with `T_active > 0`,
        then `T_active * R > R_file`, forcing warp occupancy reduction. -/
theorem register_occupancy_threshold
    (R R_max T_active R_file : Nat)
    (hT : 0 < T_active)
    (hfit : T_active * R_max ≤ R_file) :
    (R ≤ R_max → T_active * R ≤ R_file) ∧
    (T_active * R_max = R_file → R_max < R → R_file < T_active * R) := by
  constructor
  · intro hle
    exact Nat.le_trans (Nat.mul_le_mul_left T_active hle) hfit
  · intro heq hgt
    rw [← heq]
    exact Nat.mul_lt_mul_of_pos_left hgt hT

/-- Theorem 5: Zero Register Spills Iff Within Per-Thread Register Budget.
    `spillRegs R R_cap = 0` holds iff `R <= R_cap`, and `R > R_cap` implies
    strictly positive register spilling (`spillRegs R R_cap > 0`). -/
theorem zero_spill_iff_within_budget (R R_cap : Nat) :
    (spillRegs R R_cap = 0 ↔ R ≤ R_cap) ∧
    (R_cap < R → 0 < spillRegs R R_cap) := by
  unfold spillRegs
  constructor
  · constructor
    · intro h0
      omega
    · intro hle
      omega
  · intro hgt
    omega

/-- Theorem 6: Exact Spill-Penalty Crossover Theorem.
    Suppose fusion saves `bSaved = bUnfused - bFused` HBM bytes (`bFused <= bUnfused`)
    but incurs `bSpill` bytes of local-memory spill traffic:
    (a) Fusion strictly reduces total traffic iff `bSpill < bSaved`.
    (b) Whenever `bSaved <= bSpill`, over-fusion yields equal or worse traffic than unfused
        (`bUnfused <= effectiveTraffic bFused bSpill`). -/
theorem spill_penalty_crossover
    (bUnfused bFused bSpill : Nat) (hle : bFused ≤ bUnfused) :
    (effectiveTraffic bFused bSpill < bUnfused ↔ bSpill < bUnfused - bFused) ∧
    (bUnfused - bFused ≤ bSpill → bUnfused ≤ effectiveTraffic bFused bSpill) := by
  unfold effectiveTraffic
  constructor
  · constructor
    · intro hlt
      omega
    · intro hsp
      omega
  · intro hge
    omega

/-- Theorem 7: FuseBound-ElemOps Strictly Dominates Partial Fusion and Unfused Eager.
    With exact tensor-pass counts `7` (FuseBound), `9` (Partial), and `13` (Unfused Eager),
    for any positive tensor byte size `E > 0`, `B_fusebound < B_partial < B_unfused`. -/
theorem fusebound_strictly_dominates_passes (elemBytes : Nat) (hb : 0 < elemBytes) :
    hbmBytes 7 elemBytes < hbmBytes 9 elemBytes ∧
    hbmBytes 9 elemBytes < hbmBytes 13 elemBytes := by
  unfold hbmBytes
  constructor
  · exact Nat.mul_lt_mul_of_pos_right (by omega) hb
  · exact Nat.mul_lt_mul_of_pos_right (by omega) hb

/-- Theorem 8: Kernel Launch Overhead Reduction Bound.
    Fusing `kU` eager kernels into `kF < kU` fused kernels with per-launch latency `L > 0`
    strictly reduces total launch overhead by `(kU - kF) * L > 0`. -/
theorem launch_overhead_reduction_bound
    (kU kF L : Nat) (hk : kF < kU) (hL : 0 < L) :
    kF * L + (kU - kF) * L = kU * L ∧
    0 < (kU - kF) * L := by
  constructor
  · rw [← Nat.add_mul]
    have hsub : kF + (kU - kF) = kU := by omega
    rw [hsub]
  · have hdiff : 0 < kU - kF := by omega
    exact Nat.mul_pos hdiff hL

/-- Theorem 9: Arithmetic Intensity Strictly Increases Under Spill-Free Fusion.
    With constant FLOPs `F > 0` and strictly reduced HBM traffic `B_f < B_u`,
    fused arithmetic intensity `F / B_f` strictly exceeds unfused `F / B_u`
    (cross-multiplied: `F * B_f < F * B_u`). -/
theorem arithmetic_intensity_increases
    (F bF bU : Nat) (hF : 0 < F) (hlt : bF < bU) :
    F * bF < F * bU := by
  exact Nat.mul_lt_mul_of_pos_left hlt hF

/-- Theorem 10: Roofline Memory-Bound Dominance.
    Whenever compute time `tComp` is strictly below memory time `tMem`,
    the roofline execution time `max(tComp, tMem)` equals `tMem`, so reducing
    `tMem` (while staying above `tComp`) directly reduces wall-clock latency 1-for-1. -/
theorem roofline_memory_bound_dominance (tComp tMem : Nat) (h : tComp ≤ tMem) :
    rooflineTime tComp tMem = tMem := by
  unfold rooflineTime
  exact Nat.max_eq_right h

end FuseBoundElemOps
