# Ledger: Datacenter Rack-Level Dynamic Power Capping & Inference Throughput-per-Watt Pareto
- **Directory:** `datacenter-ups-power-capping-sla/`
- **Audit Section(s):** `Wave 80 — Datacenter Rack-Level Dynamic Power Capping & Inference Throughput-per-Watt Pareto`
- **Verification Contract:** `python3 datacenter-ups-power-capping-sla/verify.py` (`PASS`), `/usr/bin/lean datacenter-ups-power-capping-sla/proofs.lean` (`PASS`), `pytest -q datacenter-ups-power-capping-sla/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 80 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Workload-Aware-Marginal-TPW-Capper`** | `[PROMISING]` | `0` breaker trips, `0` SLA violations, `+46.6%–50.6%` tokens/Joule vs uncapped D2 (`3.62–3.84` vs `2.41–2.62 tok/J`), and `+1.7%–4.8%` more tokens than uniform D1 (`0` vs `5` derate SLA viol). | Exact DVFS inverse (`1.11e-16`) | Requires disaggregated prefill/decode pool telemetry |
| **`UPS-Battery-Shaved-Pareto-MPC`** | `[PROMISING]` | Strictly boosts served tokens over Alg1 (`+1.9%–3.5%`, up to `124.41M` vs `122.05M`) with `0` PDU trips, `0` SLA violations, `>= 15%` UPS SoC floor, and `3.55–3.85 tok/J`. | Exact energy balance | Requires rack-local UPS/BESS peak-shaving buffer (`480 kJ`, `12 kW` max discharge) |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving rack-cap safety, Pareto dominance of phase-aware reallocation, and UPS energy floor preservation. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Uniform-Equal-Rack-Cap`** | `[NOT PROMISING]` | Loses `1.8M–5.6M` tokens vs Alg1 and incurs `5` TTFT SLA violations during utility DR derate. | Exact baseline | Wastes watts above decode memory-wall knee (`f = 0.68`) |
| **Dead End D2: `Uncapped-MaxTDP-Burst`** | `[NOT PROMISING]` | Trips rack PDU breaker on `60/60` (`100%`) intervals (`89.6 kW > 56 kW`) with worst TPW (`2.41–2.62 tok/J`). | Exact baseline | Uncoordinated 700 W/GPU operation exceeds rack PDU rating |
| **Dead End D3: `Aggressive-MinFreq-EcoCap`** | `[NOT PROMISING]` | Violates TTFT/TPOT SLAs on `60/60` (`100%`) intervals at `f = 0.50`. | Exact baseline | Static minimum-frequency cap collapses prefill/decode latency |

## Reusable Verified Primitives (For Other Problems)
- **`gpu_power_w` & `inv_gpu_power_f` & `_allocate_phase_aware`** (`datacenter-ups-power-capping-sla/simulator.py`): Exact superlinear DVFS power-frequency model and phase-asymmetric KKT/UPS rack power allocator.
- **Lean 4.36.0 Power-SLA Theorems (`datacenter-ups-power-capping-sla/proofs.lean`)**: 10 zero-dependency theorems (`power_reallocation_conserves_rack_budget`, `phase_aware_pareto_dominates_uniform`, `ups_energy_floor_preserved`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D1 — Distribute rack power cap equally across all 128 GPUs regardless of prefill vs decode phase.
  - **`breaks_at`:** Under `46 kW` DR derate (`359 W/GPU`), uniform capping drops prefill below `f = 0.72` (causing `5` TTFT SLA violations) while still over-powering HBM-bound decode GPUs above `f_knee = 0.68`.
  - **`salvage`:** Uniform capping is only Pareto-optimal when all GPUs run identical compute-bound workloads.
  - **`closeness`:** Clamp decode GPUs to `f_knee` (or `tpot_sla_f_min` under derate) via `Workload-Aware-Marginal-TPW-Capper`.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Run all GPUs uncapped at `700 W` max TDP.
  - **`breaks_at`:** `128 * 700 W = 89.6 kW` exceeds both the `56 kW` nominal and `46 kW` derated PDU caps on `60/60` steps, tripping rack breakers and yielding `2.41–2.62 tok/J`.
  - **`salvage`:** Peak TDP `f = 1.0` is usable briefly on prefill GPUs only when backed by UPS discharge + decode capping.
  - **`closeness`:** Enforce `P_grid <= P_cap` with `UPS-Battery-Shaved-Pareto-MPC`.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Pin all GPUs to `f = 0.50` static eco frequency to minimize rack power.
  - **`breaks_at`:** `f = 0.50` falls below both `ttft_sla_f_min = 0.72` and `tpot_sla_f_min = 0.62`, causing `60/60` (`100%`) SLA violations.
  - **`salvage`:** Low-frequency eco states remain safe during idle/valley periods when demand `< 0.5`.
  - **`closeness`:** Track real-time prefill/decode demand and enforce SLA frequency floors in `_allocate_phase_aware`.
