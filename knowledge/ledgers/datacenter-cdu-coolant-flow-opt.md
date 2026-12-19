# Ledger: Direct-to-Chip Liquid-Cooling CDU Flow-Rate & Supply-Temperature Co-Optimization
- **Directory:** `datacenter-cdu-coolant-flow-opt/`
- **Audit Section(s):** `Wave 70 — Direct-to-Chip Liquid-Cooling CDU Flow-Rate & Supply-Temperature Co-Optimization`
- **Verification Contract:** `python3 datacenter-cdu-coolant-flow-opt/verify.py` (`PASS`), `/usr/bin/lean datacenter-cdu-coolant-flow-opt/proofs.lean` (`PASS`), `pytest -q datacenter-cdu-coolant-flow-opt/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 70 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Coupled-KKT-FlowTemp-CoOpt`** | `[PROMISING]` | Cuts total cooling overhead (`PUE - 1`) by `>= 65%` vs D1 and `>= 50%` vs D2 with `0` thermal violations across 96–140 kW DLC racks. | Exact ODE (`< 1e-10 C` vs RK4) | Requires variable-speed CDU pump + dynamic facility water temperature reset |
| **`MPC-ThermalInertia-Feedforward`** | `[PROMISING]` | Strictly beats steady-state KKT on cooling overhead with `0` thermal violations by absorbing 10s GEMM/MoE spikes in `C_pkg`. | Exact ODE (`< 1e-10 C` vs RK4) | Needs short-horizon (`4`-step / 20s) rack power telemetry/lookahead |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 8x cubic pump scaling, 87.5% flow-halving savings, and free-cooling lift elimination. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Static-MaxFlow-ColdSupply`** | `[NOT PROMISING]` | Runs at max flow (`3.5 kg/s`) and `18C` cold supply; `> 3x` higher cooling overhead (`PUE - 1`) than co-optimization. | Exact baseline | Cubic pump penalty + mechanical chiller lock-in |
| **Dead End D2: `FlowOnly-FixedColdTemp`** | `[NOT PROMISING]` | Scales pump flow but locks `T_sup = 20C`, forfeiting `> 50%` of cooling savings from warm-water economizer operation. | Exact baseline | Chiller lift dominates once pump flow is throttled |
| **Dead End D3: `Naive-HotSupply-Underflow`** | `[NOT PROMISING]` | Fails thermally on `>= 15%` of steps (`Tj > T_max`) during transient AI bursts. | Exact ODE | Warm `42C` supply + low flow leaves insufficient thermal headroom |

## Reusable Verified Primitives (For Other Problems)
- **`step_thermal_ode` & `_solve_kkt_steady_state` & `_solve_mpc_step`** (`datacenter-cdu-coolant-flow-opt/simulator.py`): Exact analytical DLC thermal-capacitance integrator and 1D-reduced KKT/MPC CDU controllers.
- **Lean 4.36.0 CDU Thermal-Hydraulic Theorems (`datacenter-cdu-coolant-flow-opt/proofs.lean`)**: 10 zero-dependency theorems (`pump_affinity_double_flow_8x`, `pump_halving_saves_7_8ths`, `free_cooling_zero_mechanical_lift`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Operate direct-to-chip CDU at constant maximum flow (`3.5 kg/s`) and `18C` chilled water.
  - **`breaks_at`:** Cubic pump affinity (`k_p * m^3` reaches `13.7 kW`) plus mechanical chiller lift (`T_sup = 18C < T_amb + 5C`) inflate cooling overhead by `> 3x`.
  - **`salvage`:** Maximum flow remains a valid emergency thermal-runaway fallback.
  - **`closeness`:** Jointly modulate `m_dot` and `T_sup` via `Coupled-KKT-FlowTemp-CoOpt`.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Modulate CDU pump flow proportionally to IT load while keeping facility supply temperature fixed at `20C`.
  - **`breaks_at`:** Because `20C < T_amb + 5C` across `22–28C` ambient climates, mechanical chillers never disengage, leaving `> 50%` of cooling PUE savings unrealized.
  - **`salvage`:** Variable-speed pump control already eliminates most of the cubic pump penalty.
  - **`closeness`:** Couple flow modulation with warm-water supply reset (`30–40C`) to unlock free-cooling economizer mode.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Run `42C` warm supply with aggressive low-flow proportional scaling without dynamic thermal-margin checks.
  - **`breaks_at`:** During `>= 94%` peak GEMM/MoE bursts (`115–140 kW`), `dT_cool/2 + P_IT * R_cp` pushes `Tj > 83C` on `>= 15%` of steps, triggering GPU thermal throttling.
  - **`salvage`:** Warm supply temperatures (`32–39C`) are safe when paired with sufficient flow and thermal-inertia MPC.
  - **`closeness`:** Enforce exact 1-step ODE feasibility `Tj(t+dt) <= T_max - margin` via `MPC-ThermalInertia-Feedforward`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `MPC-ThermalInertia-Feedforward` with GPU power-capping DVFS (`gpu-power-capping-dvfs-energy-opt/`) to shave 10-second thermal peaks during extreme ambient heatwaves (`T_amb > 38C`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 70 (Direct-to-Chip CDU Flow & Supply-Temp Co-Optimization):** `[Empirical Note — Promising]` `Coupled-KKT-FlowTemp-CoOpt` and `MPC-ThermalInertia-Feedforward` cut rack+chiller cooling overhead (`PUE - 1`) by `>= 65%` vs static max-flow cold supply and `>= 50%` vs flow-only cold supply with `0` thermal violations and `10` Lean 4.36.0 proofs (`datacenter-cdu-coolant-flow-opt/`).
- **Wave 70:** `[Empirical Note — Not Promising / Falsified]` Static max-flow cold supply (`> 3x` overhead), flow-only fixed `20C` supply (`> 50%` savings lost), and naive `42C` underflow (`>= 15%` thermal violations) are falsified (`datacenter-cdu-coolant-flow-opt/`).
