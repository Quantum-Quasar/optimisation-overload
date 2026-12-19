# Ledger: On-Site BESS + Demand-Response Peak Shaving for 100MW+ AI Campuses
- **Directory:** `battery-bess-peak-shaving-ai/`
- **Audit Section(s):** Wave 38 — On-Site BESS + Demand-Response Peak Shaving for Bursty 100MW+ AI Campuses
- **Verification Contract:** `python3 battery-bess-peak-shaving-ai/verify.py` (`PASS`)
- **Last Updated:** Wave 38 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `Lookahead-MPC-PeakShaver`** | `[PROMISING]` | Eliminates all **`32`** ramp-rate violations (`0` viol.) and cuts peak `128.00 -> 114.31 MW` at `100%` compute | Exact 96-step FP64 + Lean 4 | Pre-charging + ramp-band tracking smooths 42 MW bursts, though BESS alone lacks MWh for 3h DR |
| **Algo 2: `Coordinated-DR-DVFS-BESS`** | `[PROMISING]` | **`0`** DR violations, **`0`** ramp violations, **`100.00 MW`** peak (`-21.88%`), **`-22.13%`** net daily cost (`$214,384.62`), **`96.55%`** throughput | Exact 96-step FP64 + Lean 4 (`dr_blended_feasibility`) | Closed-form DR deficit blending spreads minimal DVFS shed smoothly across DR window |
| **F1: `Myopic-Threshold-BESS`** | `[NOT PROMISING]` | Hits `10%` SoC cliff mid-DR: **`12`** DR violations, **`128.00 MW`** unshaved peak, `$275,615.81`/day (worse than no-BESS) | Exact 96-step FP64 | Greedy threshold without lookahead exhausts battery before peak/DR arrives |
| **F2: `No-BESS-Grid-Direct`** | `[NOT PROMISING]` | **`32`** ramp violations (max `42.0 MW/step`), **`128.00 MW`** peak, **`12`** DR violations, `$275,296.67`/day | Exact 96-step FP64 | Unbuffered AI training checkpoint restarts directly violate utility substation ramp limits |
| **F3: `OverCycled-Arbitrage-BESS`** | `[NOT PROMISING]` | Burns **`$73,719.65/day`** in quadratic C-rate battery wear — **`10.23x`** higher than Algo 2 (`$7,203.78/day`) | Exact 96-step FP64 + Lean 4 (`uniform_discharge_strictly_beats_spike`) | Quadratic C-rate degradation ($P^2$) destroys economics of max-rate ripple micro-cycling |

## Reusable Verified Primitives (For Other Problems)
- **`ClosedFormDRDeficitBlender`**: Computes $\Delta E_{\text{def}} = \max(0, E_{\text{DR,req}} - E_{\text{bess,avail}})$ and spreads constant-rate interruptible-training DVFS shedding evenly across the DR window (`battery-bess-peak-shaving-ai/simulator.py:run_coordinated_dr_dvfs_bess`, proved in `proofs.lean:dr_blended_feasibility`).
- **`AnticipatoryRampBandTracker`**: Reserves off-peak SoC top-headroom (`0.80`) for downward checkpoint dips and executes pre-DR ramp-down 1 step ahead to maintain strict $|P_{\text{grid}}(t) - P_{\text{grid}}(t-1)| \le R_{\max}$ (`simulator.py:_track_grid_target`, `proofs.lean:ramp_rate_smoothing_bound`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** F1 — Myopic fixed-threshold BESS peak shaving without workload/DR lookahead.
  - **`breaks_at`:** Any multi-hour DR event where $E_{\text{DR,req}} > E_{\text{bess,avail}}$ (`121 MWh > 75.2 MWh`) or pre-DR ripples drain SoC; hits `10%` SoC cliff mid-event, forfeiting `$35,000` DR credit and spiking peak back to `128.00 MW` (`$275,615.81/day`).
  - **`salvage`:** The fixed-cap discharge controller works when wrapped with Algo 2's pre-charge + DVFS deficit blender.
  - **`closeness`:** Only viable for isolated short spikes ($< 30\text{ min}$) well inside usable BESS MWh.
- **`kind`:** `hardware_wall`
  - **`strategy`:** F2 — Direct utility grid draw without on-site energy storage on 100MW+ AI campuses.
  - **`breaks_at`:** Bursty training checkpoint restarts & serving transitions (`42.0 MW / 15-min` jump vs `10.0 MW` substation ramp limit), triggering `32` ramp violations and `12` DR violations.
  - **`salvage`:** Baseline unbuffered load trace serves as the exact reference for BESS sizing.
  - **`closeness`:** Only viable on campuses with oversized utility feeders ($> 1.5\times$ peak) and zero DR participation.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F3 — Aggressive max-C-rate (`45 MW`) alternating micro-cycling to flatten every load ripple.
  - **`breaks_at`:** Quadratic C-rate LFP degradation (`$0.45 * P^2/step`), driving daily wear cost to `$73,719.65/day` (`10.23x` Algo 2 wear), wiping out all energy/demand savings.
  - **`salvage`:** Deadband-filtered low-C-rate ramp smoothing retains ramp compliance at `< 10%` of the wear cost.
  - **`closeness`:** Only viable if future solid-state/supercapacitor storage eliminates quadratic C-rate degradation.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Coordinated-DR-DVFS-BESS` to stochastic multi-day weather/price forecasts with chance-constrained SoC reserves.
- [ ] Compose with two-phase immersion cooling (`immersion-two-phase-cooling-opt/`) to co-schedule subcooling pre-chill during off-peak valleys.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 38 (100MW+ AI Campus BESS + DR Peak Shaving):** `[Empirical Note — Promising]` `Coordinated-DR-DVFS-BESS` eliminates all `32` utility ramp-rate violations and `12` DR violations, trims peak grid draw by `21.88%` (`128 -> 100 MW`), cuts net daily campus cost by `22.13%`, and retains `96.55%` AI compute throughput, falsifying myopic threshold shaving (SoC cliff back to `128 MW`) and aggressive ripple micro-cycling (`10.23x` wear blowup) (`battery-bess-peak-shaving-ai/`, 10 Lean 4.36.0 theorems).
