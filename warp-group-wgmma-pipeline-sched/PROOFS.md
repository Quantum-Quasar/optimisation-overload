# Formal Proofs: WGMMA (`64xNx16`) Warp-Group Producer-Consumer Scheduling

All 10 theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## Summary of Theorems

1. **`asym_reg_40_232_fits_sm_regfile`**: Asymmetric `setmaxnreg` (`40` producer + `232 x 2` consumers) uses `64,512 <= 65,536` registers (`0` spills).
2. **`uniform_reg_232_overflows_sm_regfile`**: Dead End D1 (uniform `232` regs across 3 WGs) requires `89,088 > 65,536` registers (`23,552` register overflow).
3. **`setmaxnreg_reclaims_24576_regs`**: `setmaxnreg.dec 40` reclaims exactly `24,576` 32-bit registers from the producer warpgroup.
4. **`asym_strictly_saves_regs`**: For any `pRegs < cRegs`, asymmetric register allocation strictly lowers total SM register pressure.
5. **`wait_group_0_exposes_96_cycles`**: Dead End D2 (`wgmma.wait_group 0`) exposes `96` stall cycles per K-slice on `64x128x16`.
6. **`wait_group_2_achieves_zero_stall`**: Pipelined `wgmma.wait_group 2` reduces WGMMA wait stall to `0` cycles on `64x128x16`.
7. **`wait_group_stall_antitone`**: Exposed WGMMA wait stall is monotonically non-increasing in in-flight `wait_group` depth.
8. **`two_consumer_wgs_double_row_tile`**: Two consumer warpgroups process `128` rows/CTA (`2x` vs single-WG fallback).
9. **`reg_usage_monotone_in_consumer_regs`**: SM register pressure is monotonically non-decreasing in consumer registers/thread.
10. **`asym_reg_headroom_1024`**: `40/232/232` allocation leaves exactly `1,024` registers of headroom inside the `65,536` SM register file.
