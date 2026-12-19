# Ledger: HBM4E Custom Logic Base-Die Near-Memory Reduction & Bank-Level Command Coalescing
- **Directory:** `hbm4e-custom-logic-base-die-opt/`
- **Audit Section(s):** `Wave 71 — HBM4E Custom Logic Base-Die Near-Memory Reduction & Bank-Level Command Coalescing`
- **Verification Contract:** `python3 hbm4e-custom-logic-base-die-opt/verify.py` (`PASS`), `/usr/bin/lean hbm4e-custom-logic-base-die-opt/proofs.lean` (`PASS`), `pytest -q hbm4e-custom-logic-base-die-opt/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 71 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`BaseDie-TreeReduce-Coalesce`** | `[PROMISING]` | `0.0%` BG conflicts, `8x–32x` off-package I/O reduction, `>= 3.0x` lower energy vs host pull, `< 1e-12` FP64 parity. | Exact (`< 1e-12` FP64) | Still exposes `tRP + tRCDRD` once per 1 KB row and unpipelined tree drain |
| **`TSV-Pipelined-FusedRed-ThermalGuard`** | `[PROMISING]` | `>= 1.50x` faster than Alg 1, `>= 4.0x` vs D1, `>= 6.0x` vs D2, `>= 2.5x` vs D3; holds `T_j <= 85.0C` (`< 1%` refresh stall). | Exact (`< 1e-12` FP64) | Requires fan-in `R >= 4` and contiguous 1 KB super-row streams |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `(R+1)x` I/O reduction, `> 3x–4x` energy gain, XOR BG conflict-freedom, and `> 60x` refresh savings. | Exact (machine-checked) | Unconditional over exact natural & `Fin 4` arithmetic |
| **Dead End D1: `Host-Pull-NoBaseDieReduce`** | `[NOT PROMISING]` | Off-package 2048-bit bus bottleneck + `3.9 pJ/bit` PHY energy (`>= 4.0x` slower, `>= 3.0x` higher energy than Alg 2). | Exact baseline | Saturated by off-package I/O whenever `R >= 2` |
| **Dead End D2: `Uncoalesced-Random-BankCmd`** | `[NOT PROMISING]` | `> 85%` same-BG `tCCD_L` conflicts + frequent row misses (`>= 6.0x` slower than Alg 2). | Exact | 32B uncoalesced requests destroy row-buffer and BG parallelism |
| **Dead End D3: `Unthrottled-Overclock-BaseDie`** | `[NOT PROMISING]` | `98.5C` junction temp triggers `tREFI/2` 2x all-bank refresh (`> 20%` stall) + emergency throttling (`>= 2.5x` slower than Alg 2). | Exact | DRAM retention cliff at `85C` penalizes unthrottled base-die power |

## Reusable Verified Primitives (For Other Problems)
- **`xor_swizzle_bg` & `evaluate_policy`** (`hbm4e-custom-logic-base-die-opt/simulator.py`): HBM4E 64-PC TSV near-memory reduction & thermal-guarded command-coalescing model.
- **Lean 4.36.0 HBM4E Base-Die Theorems (`hbm4e-custom-logic-base-die-opt/proofs.lean`)**: 10 zero-dependency theorems (`basedie_cuts_io_by_fanin_plus_one`, `basedie_energy_beats_host_3x_for_r_ge_8`, `thermal_guard_cuts_refresh_over_60x`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Pulling all unreduced partial vectors across the off-package HBM4E I/O bus to the host GPU.
  - **`breaks_at`:** Any reduction with fan-in `R >= 4` saturates the 2048 GB/s off-package bus (`0.5x` internal TSV BW) and burns `3.9 pJ/bit` (`>= 4.0x` slower and `>= 3.0x` higher energy than Alg 2).
  - **`salvage`:** Host-side reduction remains valid only for `R = 1` identity copies or non-associative host-only ops.
  - **`closeness`:** Move associative reductions (`sum`, `max`, `MoE combine`) onto the 3nm logic base die (`TSV-Pipelined-FusedRed-ThermalGuard`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Issuing uncoalesced 32B near-memory reads directly to base-die ALUs without bank-group XOR swizzling.
  - **`breaks_at`:** `> 85%` same-BG `tCCD_L` conflicts plus 50% row misses collapse effective TSV throughput (`>= 6.0x` slower than Alg 2).
  - **`salvage`:** Base-die ALU tree remains intact once front-end request coalescing is added.
  - **`closeness`:** Coalesce into 256B 4-BG bursts with `xor_swizzle_bg`.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Overclocking base-die reduction ALUs to 45W without thermal-budget pacing.
  - **`breaks_at`:** Junction temperature crosses the `85C` DRAM retention cliff (`98.5C`), triggering `tREFI/2` 2x refresh (`> 20%` stall) and `1.45x` thermal DVFS throttling (`>= 2.5x` slower than Alg 2).
  - **`salvage`:** Pipelined SRAM accumulators work at `<= 28W` TDP without crossing `85C`.
  - **`closeness`:** Cap base-die power at `<= 28W` with `REFsb` staggered per-bank refresh.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend base-die reduction to fused FP8/MXFP4 dequantize-and-reduce for 1T-parameter MoE expert scatter-gather.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 71 (HBM4E Logic Base-Die Reduction):** `[Empirical Note — Promising]` `TSV-Pipelined-FusedRed-ThermalGuard` achieves `>= 4.0x` speedup and `>= 3.0x` energy savings over host-side reduction while holding `T_j <= 85C` with `< 1e-12` FP64 parity and `10` Lean 4.36.0 proofs (`hbm4e-custom-logic-base-die-opt/`).
- **Wave 71:** `[Empirical Note — Not Promising / Falsified]` Host-pull reduction (`>= 4.0x` slower), uncoalesced 32B near-memory reads (`>= 6.0x` slower), and unthrottled 45W base-die overclocking (`>= 2.5x` slower due to `> 85C` refresh cliff) are falsified (`hbm4e-custom-logic-base-die-opt/`).
