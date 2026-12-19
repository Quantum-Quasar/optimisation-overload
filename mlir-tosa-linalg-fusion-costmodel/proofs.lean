/-!
# Formal Proofs: Analytical Roofline + Memory-Reuse Cost Model for MLIR Fusion
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace MlirTosaLinalgFusionCostmodel

/-- Hardware register cap per thread on H100/Ada SMs. -/
def maxRegsPerThread : Nat := 255

/-- Spilled registers per thread when live registers exceed 255. -/
def spilledRegs (liveRegs : Nat) : Nat := liveRegs - maxRegsPerThread

/-- Unfused HBM traffic for two sequential ops of tensor size `B`: read+write each = `4 * B`. -/
def unfusedTwoOpBytes (B : Nat) : Nat := 4 * B

/-- Fused HBM traffic for two sequential ops: eliminates intermediate write + read = `2 * B`. -/
def fusedTwoOpBytes (B : Nat) : Nat := 2 * B

/-- Active warps per SM given `regsPerWarp` out of 65536 SM registers, capped at 64 warps. -/
def activeWarps (regsPerWarp : Nat) : Nat :=
  if regsPerWarp = 0 then 64 else min 64 (65536 / regsPerWarp)

/-- Theorem 1: Fusing two sequential producer-consumer ops halves HBM tensor traffic. -/
theorem fusion_halves_two_op_hbm (B : Nat) :
    unfusedTwoOpBytes B = 2 * fusedTwoOpBytes B := by
  unfold unfusedTwoOpBytes fusedTwoOpBytes
  omega

/-- Theorem 2: For any non-empty tensor `B > 0`, fusion strictly reduces HBM tensor bytes. -/
theorem fusion_strictly_reduces_hbm (B : Nat) (hB : 0 < B) :
    fusedTwoOpBytes B < unfusedTwoOpBytes B := by
  unfold fusedTwoOpBytes unfusedTwoOpBytes
  omega

/-- Theorem 3: Live register count `<= 255` implies zero spilled registers. -/
theorem no_spill_within_budget (r : Nat) (hr : r ≤ maxRegsPerThread) :
    spilledRegs r = 0 := by
  unfold spilledRegs maxRegsPerThread at *
  omega

/-- Theorem 4: Exceeding 255 registers strictly causes positive register spill count. -/
theorem spill_strictly_positive_over_budget (r : Nat) (hr : maxRegsPerThread < r) :
    0 < spilledRegs r := by
  unfold spilledRegs maxRegsPerThread at *
  omega

/-- Theorem 5: Register-file occupancy at 32 regs/thread (1024 regs/warp) reaches full 64 warps. -/
theorem full_occupancy_at_32_regs :
    activeWarps 1024 = 64 := by decide

/-- Theorem 6: Higher register footprint per warp (2048 vs 1024) strictly reduces active warps (32 < 64). -/
theorem occupancy_drops_at_64_regs :
    activeWarps 2048 < activeWarps 1024 := by decide

/-- Theorem 7: Exact fusion profitability condition: fusion wins iff spill penalty < saved HBM time. -/
theorem fusion_profitable_iff (tUnfused tSaved tSpill : Nat) (hSaved : tSaved ≤ tUnfused) :
    (tUnfused - tSaved + tSpill < tUnfused) ↔ (tSpill < tSaved) := by
  omega

/-- Theorem 8: Zero-regression safety invariant: taking min(fused, unfused) never exceeds unfused cost. -/
theorem dp_zero_regression_invariant (tFused tUnfused : Nat) :
    min tFused tUnfused ≤ tUnfused := by
  omega

/-- Theorem 9: Multi-op chain of `n` ops saves `2 * (n - 1) * B` intermediate HBM bytes when fused. -/
theorem chain_hbm_savings (n B : Nat) (hn : 1 ≤ n) :
    2 * n * B - 2 * B = 2 * (n - 1) * B := by
  have h1 : 2 * (n - 1) * B + 2 * B = 2 * n * B := by
    cases n with
    | zero => omega
    | succ k =>
      simp only [Nat.add_sub_cancel]
      have h2 : 2 * (k + 1) = 2 * k + 2 := by omega
      rw [h2, Nat.add_mul]
  omega

/-- Theorem 10: Greedy all-fusion of 8 ops averaging 45 live regs each exceeds the 255 reg budget. -/
theorem greedy_8op_exceeds_reg_budget :
    maxRegsPerThread < 8 * 45 := by decide

end MlirTosaLinalgFusionCostmodel
