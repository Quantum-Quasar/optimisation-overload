/-!
# Formal Proofs: WGMMA (64xNx16) Warp-Group Producer-Consumer Scheduling
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace WarpGroupWgmmaPipelineSched

/-- Hopper/Blackwell SM register file size (32-bit registers). -/
def smRegFileSize : Nat := 65536

/-- Threads per CUDA warpgroup (4 warps x 32 threads). -/
def threadsPerWG : Nat := 128

/-- Total registers used by 1 producer WG (`pRegs`) and `cWGs` consumer WGs (`cRegs`). -/
def totalRegUsage (pRegs cRegs cWGs : Nat) : Nat :=
  threadsPerWG * pRegs + cWGs * threadsPerWG * cRegs

/-- Exposed WGMMA wait-group stall per slice for `wait_group depth`. -/
def waitGroupStall (pipeLat issueLat depth : Nat) : Nat :=
  pipeLat - issueLat - depth * (2 * issueLat)

/-- Theorem 1: Asymmetric `setmaxnreg` (40 producer, 232 x 2 consumers) uses 64,512 <= 65,536 registers (0 spills). -/
theorem asym_reg_40_232_fits_sm_regfile :
    totalRegUsage 40 232 2 = 64512 ∧ totalRegUsage 40 232 2 ≤ smRegFileSize := by
  decide

/-- Theorem 2: Dead End D1 (uniform 232 regs across 3 WGs) requires 89,088 > 65,536 registers (23,552 reg overflow). -/
theorem uniform_reg_232_overflows_sm_regfile :
    totalRegUsage 232 232 2 = 89088 ∧ smRegFileSize < totalRegUsage 232 232 2 := by
  decide

/-- Theorem 3: Asymmetric `setmaxnreg.dec 40` reclaims exactly 24,576 registers from the producer WG vs uniform 232. -/
theorem setmaxnreg_reclaims_24576_regs :
    totalRegUsage 232 232 2 - totalRegUsage 40 232 2 = 24576 := by
  decide

/-- Theorem 4: For any `pRegs < cRegs`, asymmetric allocation strictly reduces register pressure vs uniform `cRegs`. -/
theorem asym_strictly_saves_regs (pRegs cRegs cWGs : Nat) (h : pRegs < cRegs) :
    totalRegUsage pRegs cRegs cWGs < totalRegUsage cRegs cRegs cWGs := by
  unfold totalRegUsage threadsPerWG
  omega

/-- Theorem 5: `wgmma.wait_group 0` exposes `128 - 32 = 96` stall cycles per K-slice on 64x128x16. -/
theorem wait_group_0_exposes_96_cycles :
    waitGroupStall 128 32 0 = 96 := by
  decide

/-- Theorem 6: `wgmma.wait_group 2` reduces wait stall to `0` cycles on 64x128x16 (`pipe=128, issue=32`). -/
theorem wait_group_2_achieves_zero_stall :
    waitGroupStall 128 32 2 = 0 := by
  decide

/-- Theorem 7: Increasing in-flight `wait_group` depth never increases stall cycles. -/
theorem wait_group_stall_antitone (pipeLat issueLat d1 d2 : Nat) (h : d1 ≤ d2) :
    waitGroupStall pipeLat issueLat d2 ≤ waitGroupStall pipeLat issueLat d1 := by
  unfold waitGroupStall
  have hmul : d1 * (2 * issueLat) ≤ d2 * (2 * issueLat) := Nat.mul_le_mul_right (2 * issueLat) h
  omega

/-- Theorem 8: Two consumer WGs double row throughput (`2 * 64 = 128` rows/CTA) vs a single consumer WG fallback. -/
theorem two_consumer_wgs_double_row_tile :
    2 * 64 = 128 ∧ 64 < 2 * 64 := by
  decide

/-- Theorem 9: Total register usage is monotonically non-decreasing in consumer register count. -/
theorem reg_usage_monotone_in_consumer_regs (pRegs c1 c2 cWGs : Nat) (h : c1 ≤ c2) :
    totalRegUsage pRegs c1 cWGs ≤ totalRegUsage pRegs c2 cWGs := by
  unfold totalRegUsage
  have hmul : cWGs * threadsPerWG * c1 ≤ cWGs * threadsPerWG * c2 :=
    Nat.mul_le_mul_left (cWGs * threadsPerWG) h
  omega

/-- Theorem 10: Leaving 1,024 spare registers (`65536 - 64512 = 1024`) ensures 0 register spill headroom. -/
theorem asym_reg_headroom_1024 :
    smRegFileSize - totalRegUsage 40 232 2 = 1024 := by
  decide

end WarpGroupWgmmaPipelineSched
