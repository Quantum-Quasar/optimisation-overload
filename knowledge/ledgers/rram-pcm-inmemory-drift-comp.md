# Ledger: ReRAM/PCM Analog Crossbar Conductance-Drift Compensation & Refresh Co-Optimization
- **Directory:** `rram-pcm-inmemory-drift-comp/`
- **Audit Section(s):** `Wave 43`
- **Verification Contract:** `python3 rram-pcm-inmemory-drift-comp/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Banded-Affine-GDC` | `[PROMISING]` | `2.22%` 24h MVM error (`12.94x` lower than F2, `21.40x` vs F1) using 5 pilot cells/tile | Deterministic FP64 + 10 Lean 4 theorems | Piecewise-linear inverse over 4 conductance bands cancels state-dependent $\nu(G)$ |
| `Endurance-Aware-Adaptive-Refresh-CoOpt` | `[PROMISING]` | $T_{\text{opt}} = 8.11\times 10^6\,\text{s}$ (`93.9` days), `20` writes / 5yr (`0.0020%` endurance, `<0.0001%` energy overhead) | Deterministic FP64 + Lean 4 | Geometric log-time bisection maximizes safe refresh period under `3.0%` MVM error cap |
| `Uncompensated-Static-Crossbar` | `[NOT PROMISING]` | `47.60%` 24h MVM error (`15.9x` over budget) | Deterministic FP64 | Raw power-law decay destroys inference within minutes |
| `Global-Scalar-Only-GDC` | `[NOT PROMISING]` | `28.80%` 24h MVM error (`9.6x` over budget) | Deterministic FP64 | Single tile multiplier fails when $\nu(G) \in [0.032, 0.108]$ varies across states |
| `Aggressive-10s-Periodic-Refresh` | `[NOT PROMISING]` | `15,778,800` writes / 5yr (`1577.9%` endurance), dies in `0.317 yr` | Exact analytical + Lean 4 | Reprogramming every 10s exhausts $10^6$-cycle PCM/ReRAM endurance in 3.8 months |

## Reusable Verified Primitives (For Other Problems)
- **`PiecewiseAffinePilotDriftInverse`**: $O(B)$ pilot-cell monotone piecewise-linear inverse for state-dependent analog drift (`simulator.py::eval_mvm_rel_error`, `proofs.lean::pilot_cell_overhead_sublinear`).
- **`LogTimeEnduranceBisection`**: Geometric bisection on log-time drift axis bounded by endurance criterion $L \le N_{\text{end}} \cdot T$ (`simulator.py::algo2_coopt_refresh_period`, `proofs.lean::endurance_violation_criterion`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Uncompensated-Static-Crossbar` — deploy programmed PCM/ReRAM weights without drift calibration.
  - **`breaks_at`:** Relative MVM L2 error hits `47.60%` at `t = 86,400s` (breaches `3.0%` accuracy ceiling within minutes).
  - **`salvage`:** Differential $(G^+ - G^-)$ encoding still cancels additive common-mode offset.
  - **`closeness`:** Requires either ultra-low-drift projected-PCM ($\nu < 0.003$) or periphery drift compensation (`Algo1`).
- **`kind`:** `gap`
  - **`strategy`:** `Global-Scalar-Only-GDC` — rescale tile output by a single global drift factor $\alpha(t)$ from mid-range pilot cells.
  - **`breaks_at`:** State-dependent $\nu(G) \in [0.032, 0.108]$ causes `28.80%` residual MVM error at 24h (`proofs.lean::state_dependent_drift_residual`).
  - **`salvage`:** Works cleanly when all weights are binary/ternary (single active conductance state).
  - **`closeness`:** Replacing 1 scalar with 4-band piecewise-affine pilot inversion (`Algo1`) cuts residual error `12.94x`.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Aggressive-10s-Periodic-Refresh` — periodically reprogram all tiles every `10s` to keep raw drift small.
  - **`breaks_at`:** Consumes `15.78M` write cycles over 5 years vs `1.0M` endurance (`1577.9%` overuse), causing stuck-at cell failure in `0.317` years.
  - **`salvage`:** Periodic refresh is viable when paired with `Algo1` so $T_{\text{opt}} \ge 10^6\,\text{s}$.
  - **`closeness`:** Would require $>1.6\times 10^7$-cycle endurance (e.g., MRAM) to run 10s refresh for 5 years.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend banded pilot inversion to non-isothermal die-temperature gradients (Arrhenius accelerated drift).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 43 (`rram-pcm-inmemory-drift-comp`):** `[Empirical Note — Promising]` 4-band piecewise-affine pilot-cell compensation cuts 24h PCM/ReRAM MVM error `12.94x` vs standard global-scalar GDC (`28.80% -> 2.22%`), extending safe refresh period to `93.9` days (`20` writes over 5 years, `0.002%` endurance).
