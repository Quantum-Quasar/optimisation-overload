# Ledger: End-to-End Hardware-to-API $/1M-Token Roofline TCO Model
- **Directory:** `llm-cost-per-token-roofline-tco/`
- **Audit Section(s):** `Wave 70 — End-to-End Hardware-to-API $/1M-Token Roofline TCO Model`
- **Verification Contract:** `python3 llm-cost-per-token-roofline-tco/verify.py` (`PASS`), `/usr/bin/lean llm-cost-per-token-roofline-tco/proofs.lean` (`PASS`), `pytest -q llm-cost-per-token-roofline-tco/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 70 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Coupled-Roofline-TCO-Optimizer`** | `[PROMISING]` | Cuts blended `$/1M` tokens by `>= 3.0x` vs BF16 fixed-batch (D2) across 70B dense, 405B dense, and 671B MoE models under strict TPOT SLOs. | Exact (`< 1e-13` FP64 accounting) | Requires FP8/FP4 TensorCore support + continuous batching up to `B_max` |
| **`Disaggregated-PD-Quant-TCO-Planner`** | `[PROMISING]` | Adds `>= 1.25x` further `$/1M`-token TCO reduction over colocated Alg1 by sizing exact `P:D` pool ratios with zero prefill-decode interference. | Exact (`< 1e-13` FP64 accounting) | Requires fast KV-cache transfer fabric between prefill and decode pools |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 26,280h 3-year window, roofline bounds, FP8 2x KV concurrency, and PUE monotonicity. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `PeakFLOPS-Naive-Pricing`** | `[NOT PROMISING]` | Catastrophically underestimates true `$/1M`-token TCO by `>= 2.5x` (negative-margin API pricing trap). | Exact counterexample | Ignores decode HBM BW wall, realistic MFU, KV capacity, and OpEx |
| **Dead End D2: `Unquantized-BF16-Colocated-FixedBatch`** | `[NOT PROMISING]` | `>= 3.0x` higher `$/1M`-token TCO due to 4x larger weight reads and HBM-capped low decode concurrency (`B=16`). | Exact baseline | Leaves TensorCores starved in memory-bound decode |
| **Dead End D3: `ZeroOpEx-CapExOnly-Model`** | `[NOT PROMISING]` | Understates true hourly node TCO by `>= 12%` by ignoring PUE-amplified electricity and colocation OpEx. | Exact counterexample | Misranks power-dense air-cooled vs liquid-cooled SKUs |

## Reusable Verified Primitives (For Other Problems)
- **`compute_hourly_node_tco` & `run_disaggregated_pd_tco_planner`** (`llm-cost-per-token-roofline-tco/simulator.py`): Exact 3-year CapEx+Power+Colo TCO and roofline-coupled P:D pool sizer.
- **Lean 4.36.0 Roofline TCO Theorems (`llm-cost-per-token-roofline-tco/proofs.lean`)**: 10 zero-dependency theorems (`three_year_hours_exact`, `fp8_kv_doubles_concurrency`, `omitting_opex_understates_tco`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D1 — Estimate API token cost from datasheet peak FLOPS assuming 100% MFU and CapEx-only amortization.
  - **`breaks_at`:** Decode is HBM-bandwidth-bound with realistic `34–44%` MFU and `65%` effective cluster utilization; D1 underestimates true TCO by `>= 2.5x`.
  - **`salvage`:** Peak FLOPS remains a valid theoretical lower bound on prefill compute time.
  - **`closeness`:** Couple compute and HBM-BW rooflines with KV capacity and utilization (`Coupled-Roofline-TCO-Optimizer`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Serve unquantized BF16 weights and BF16 KV cache at fixed batch `B=16` in colocated mode.
  - **`breaks_at`:** BF16 weight reads consume `4x` more HBM bandwidth than FP4 and cap batch concurrency, inflating blended `$/1M` TCO by `>= 3.0x`.
  - **`salvage`:** BF16 remains a golden numerical-accuracy reference.
  - **`closeness`:** Quantize weights to FP4/FP8 and KV cache to FP8 with SLO-aware dynamic batching.
- **`kind`:** `gap`
  - **`strategy`:** Dead End D3 — Model cluster cost using 3-year server CapEx depreciation alone without power (`kW * PUE * $/kWh`) or colocation OpEx.
  - **`breaks_at`:** On `14.3 kW` B200 racks (`PUE 1.10`, `$0.14/kWh`, `$0.08/kW-hr` colo), omitted OpEx causes `>= 12%` systematic TCO understatement (and even worse at air-cooled `PUE 1.35`).
  - **`salvage`:** 3-year straight-line depreciation (`26,280 h`) is the largest single cost component.
  - **`closeness`:** Include PUE-scaled power and colocation OpEx via `compute_hourly_node_tco`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Disaggregated-PD-Quant-TCO-Planner` with `MPC-ThermalInertia-Feedforward` (`datacenter-cdu-coolant-flow-opt/`) to feed live dynamic PUE (`1.04–1.05`) directly into API token cost models.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 70 (End-to-End $/1M-Token Roofline TCO):** `[Empirical Note — Promising]` `Coupled-Roofline-TCO-Optimizer` and `Disaggregated-PD-Quant-TCO-Planner` cut blended `$/1M`-token TCO by `>= 3.0x` vs BF16 fixed-batch serving (with `>= 1.25x` additional gain from P:D disaggregation), exact `< 1e-13` accounting parity, and `10` Lean 4.36.0 proofs (`llm-cost-per-token-roofline-tco/`).
- **Wave 70:** `[Empirical Note — Not Promising / Falsified]` Peak-FLOPS 100%-MFU pricing (`>= 2.5x` underestimation), unquantized BF16 fixed-batch serving (`>= 3.0x` cost inflation), and CapEx-only zero-OpEx models (`>= 12%` TCO understatement) are falsified (`llm-cost-per-token-roofline-tco/`).
