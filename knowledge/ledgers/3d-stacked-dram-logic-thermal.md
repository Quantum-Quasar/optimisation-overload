# Ledger: 3D Hybrid-Bonded Logic-on-HBM Thermal-Aware Dataflow & Throttling Mitigation
- **Directory:** `3d-stacked-dram-logic-thermal/`
- **Audit Section(s):** Wave 31 — 3D Hybrid-Bonded Logic-on-HBM Thermal-Aware Dataflow & Power-Density Throttling
- **Verification Contract:** `python3 3d-stacked-dram-logic-thermal/verify.py` (`PASS`)
- **Last Updated:** Wave 31 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ThermalAware-Checkerboard-Dataflow`** (2-Phase Checkerboard Tile Scheduling) | `[PROMISING]` | `-13.01 °C` peak DRAM temp (`77.27 °C` vs `90.28 °C`), `0` thermal violations at full `f=1.0`, exact FP64 GEMM parity (`0.0` err) | Exact FP64 parity & 32-node RC solve | Requires $\le 50\%$ spatial duty factor per phase (alternating complementary tiles) |
| **`Predictive-Thermal-DVFS-Control`** ($R=G^{-1}$ Smooth Frequency Cap) | `[PROMISING]` | `0` thermal violations (`84.50 °C` peak), `+7.54%` sustained TFLOP/s (`292.65` vs `272.13`), `+2.43%` TFLOP/s/W (`1.0218` vs `0.9976`) | Exact RC solve + Lean 4 cubic Jensen proof | Requires calibrated thermal resistance matrix $G$ (offline or sensor-identified) |
| **`Contiguous-Hotspot-RowMajor-Dataflow`** (Thermal-Blind `2×4` Block Packing) | `[NOT PROMISING]` | Peak DRAM reaches `90.28 °C` (`+5.28 °C` over `85 °C` ceiling), triggering `2×` DRAM refresh overhead & throttling | Exact 32-node RC solve | Eliminates lateral heat spreading into idle tiles, concentrating vertical heat flux into DRAM |
| **`Reactive-BangBang-Thermal-Throttle`** (`1.0 / 0.45` Sawtooth Throttling) | `[NOT PROMISING]` | `10` ceiling violations (`85.24 °C` peak), `-7.01%` throughput (`272.13` TFLOP/s), `-2.37%` TFLOP/s/W | Exact transient RC + Lean 4 strict Jensen proof | Alternating $f_{\text{hi}}/f_{\text{lo}}$ wastes cubic power $P \propto f^3$ and suffers repeated hot-DRAM refresh stalls |

## Reusable Verified Primitives (For Other Problems)
- **`Cubic-Power-Strict-Jensen` (`3d-stacked-dram-logic-thermal/proofs.lean`: `cubic_power_jensen_le`, `bangbang_strictly_wastes_power`)**: Pure Lean 4 `Nat` proof of $(a+b)^3 < 4(a^3+b^3)$ for $a \ne b$, proving smooth DVFS strictly dominates bang-bang throttling on any cubic-power CMOS accelerator.
- **`3D-RC-Thermal-Matrix-Builder` (`3d-stacked-dram-logic-thermal/simulator.py`: `build_3d_thermal_matrix`, `solve_predictive_dvfs_frequency`)**: Exact SPD 3D conductance matrix builder and binary-search safe-frequency solver $f^*$ for multi-tier hybrid-bonded stacks.
- **`Checkerboard-2Phase-GEMM` (`3d-stacked-dram-logic-thermal/simulator.py`: `make_checkerboard_masks`, `verify_checkerboard_gemm_parity_fp64`)**: Bit-exact two-phase spatial checkerboard scheduler cutting peak DRAM temperature by `13.01 °C`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Packing 8 active compute tiles into a contiguous `2×4` block on a 3D hybrid-bonded logic-on-HBM stack (`34 W/tile` active power density).
  - **`breaks_at`:** Steady-state DRAM temperature hits `90.28 °C` (`+5.28 °C` above the `85.0 °C` retention ceiling; logic hits `91.92 °C`), triggering `2×` DRAM refresh bandwidth loss (`12%` vs `4%`) and forced thermal throttling.
  - **`salvage`:** Contiguous block allocation minimizes on-die wire length on planar 2D dies with ample top-side cold-plate cooling (`T_DRAM` not vertically coupled).
  - **`closeness`:** Switching to `ThermalAware-Checkerboard-Dataflow` (same 8 active tiles, 0 adjacent active neighbors) drops peak DRAM temperature by `13.01 °C` to `77.27 °C` with zero compute loss.

- **`kind`:** `known_barrier`
  - **`strategy`:** Reactive threshold-triggered bang-bang DVFS throttling (`f=1.0` until `T_DRAM > 85 °C`, then panic throttle `f=0.45` until `T_DRAM < 80 °C`).
  - **`breaks_at`:** Over a 100 s burst (`200` steps), bang-bang incurs `10` thermal violations (`85.24 °C` peak) and loses `7.01%` sustained throughput (`272.13` vs `292.65 TFLOP/s`) and `2.37%` TFLOP/s/W because convex $P(f) = c f^3$ strictly penalizes frequency oscillation (Lean 4 proved: `(a+b)^3 < 4*(a^3+b^3)` for `a ≠ b`).
  - **`salvage`:** Hardware thermal-trip comparators remain essential as a last-resort physical fail-safe underneath predictive control.
  - **`closeness`:** Replacing bang-bang with `Predictive-Thermal-DVFS-Control` (`f* = 0.9526`) eliminates all `10` violations and recovers `+7.54%` throughput.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Predictive-Thermal-DVFS-Control` to per-tile heterogeneous frequencies $f_i^*$ (higher clock on cool perimeter tiles, lower on central tiles) via convex QP optimization.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 31 (3D Hybrid-Bonded Logic-on-HBM Thermal):** `[Empirical Note — Promising]` `ThermalAware-Checkerboard-Dataflow` cuts peak 3D-stacked DRAM temperature by `13.01 °C` (`77.27 °C` vs `90.28 °C`) with exact FP64 GEMM parity (`0.0` err); on stressed contiguous workloads, `Predictive-Thermal-DVFS-Control` eliminates all `10` thermal violations (`84.50 °C` peak) and delivers `+7.54%` sustained TFLOP/s and `+2.43%` TFLOP/s/W over reactive bang-bang throttling (9 Lean 4 theorems including strict cubic Jensen's inequality).
- **Wave 31 (3D Hybrid-Bonded Logic-on-HBM Thermal):** `[Empirical Note — Not Promising / Falsified]` Thermal-blind contiguous tile packing violates the `85 °C` DRAM ceiling (`90.28 °C`); reactive bang-bang throttling wastes cubic dynamic power ($P \propto f^3$) and incurs `10` thermal violations with `-7.01%` lower sustained throughput.
