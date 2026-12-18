# Ledger: Direct-to-Chip Liquid Cooling & Rack Power-Capping Coupled Thermal-Electrical RC Simulator (120 kW NVL72)
- **Directory:** `cooling-liquid-thermal-throttling/`
- **Audit Section(s):** `Section 5.3.3`
- **Verification Contract:** `python3 cooling-liquid-thermal-throttling/verify.py` (`PASS`)
- **Last Updated:** Wave 22 (7-Loop Extension 5/7) (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ThermoMPC-NVL72`** (Smith-Predictor Coolant Feed-Forward + Iso-Pace 2-Node RC MPC) | `[PROMISING]` | Eliminates **100%** of PROCHOT cascades (`231 -> 0` events, straggler `2.50x -> 1.00x`, `max T_j = 79.69 C < 85 C`) and **100%** of 120 kW breaker violations (`1,216 -> 0`, `peak P = 119.75 kW`); raises goodput **+8.95%** (`109.21 -> 118.98 PFLOPS`) and goodput/W **+15.01%** (`1,062.77 -> 1,222.26 TFLOPS/kW`) vs Reactive PROCHOT | RK4 parity `<1e-6 K` (`6.53e-7 K`); exact $O(N)$ cap conservation; 8 Lean 4.36.0 theorems (`0 sorry`) | Requires CDU outlet telemetry (`T_cool_out`) and per-GPU $R_{jc}, R_{cf}$ calibration; iso-pace ceiling tracks the single hottest GPU unless elastic micro-batch load shifting is added |
| **`ThermoMPC-NVL72 + PhaseStagger-SlewGuard` (`G=6`)** | `[PROMISING]` | Cuts peak rack power ramp $dP/dt$ **6.152×** vs Reactive PROCHOT (`23.221 -> 3.774 kW/ms`; pure `PhaseStagger` cuts `40 -> 130 kW` ramp **5.418×** at `G=6`, **7.224×** at `G=8`) with only `17.5 ms/step` stagger; holds **0** PROCHOT, **0** cap violations, **+7.99%** goodput (`117.94 PFLOPS`), and **+17.63%** goodput/W (`1,250.18 TFLOPS/kW`) | Exact $G$-fold ramp-reduction theorem in Lean 4 + sub-ms (`0.1 ms`) electrical bus resolver | Stagger overhead $(G-1)\delta t$ must remain small relative to step time (`17.5 ms / 1000 ms = 1.75%`); degrades if step duration shrinks below `~100 ms` |
| **Reactive Hardware PROCHOT Throttling (Uncapped Max-Clock)** | `[NOT PROMISING]` | Hot-spot GPUs hit `86.15 C`, triggering **231** PROCHOT events (`2.50×` synchronous barrier straggler across all 72 GPUs), **1,216** breaker violations (`peak 133.97 kW > 120 kW`), and `23.221 kW/ms` ramp; lowest efficiency (`1,062.77 TFLOPS/kW`) | Deterministic 180 s coupled trace + Lean 4 barrier straggler theorem | Synchronous 72-GPU barrier amplifies a single `0.40x`-clamped GPU into a rack-wide `2.50x` stall |
| **Static Conservative Uniform Power Cap (`nvidia-smi -pl 680W`)** | `[NOT PROMISING]` | Wastes **26.43%** steady-state TFLOPS vs `ThermoMPC-NVL72` (`87.54` vs `118.98 PFLOPS`), freezing `max T_j = 58.28 C` (`26.7 C` unused margin) and idling `~58 kW` of paid 120 kW rack capacity | Deterministic 180 s trace + Lean 4 static-cap waste theorem | Sizing one uniform cap for worst-case summer inlet + TIM tail permanently starves all 72 GPUs |
| **Delay-Blind Thermal PID (Ignoring Coolant Transport Delay $\tau_d$)** | `[NOT PROMISING]` | Sustains severe thermal limit-cycle oscillation growing monotonically with $\tau_d$: `15.98 C -> 21.65 C -> 28.01 C -> 33.13 C` step-peak swing across $\tau_d \in \{0, 4, 8, 12\}\text{ s}$ with **7** PROCHOT crossings at $\tau_d = 8\text{ s}$ (vs `<= 1.18 C` ripple and **0** PROCHOT under Smith-predictor `ThermoMPC`) | Deterministic 180 s coolant-delay sweep (`tau_coolant = 45 s`) | Pipe transport delay $\tau_d$ adds $-\omega\tau_d$ phase lag that destabilizes reactive coolant-feedback loops |
| **Air-Cooling Extrapolation Past 70 kW/Rack** | `[NOT PROMISING]` | Dense 1U/2U air cooling (`R_air = 0.062 K/W`, `0.1925 K/kW` hot-aisle recirculation) breaches `85 C` PROCHOT at **`63.27 kW/rack`** and enters exact saddle-node leakage thermal runaway at **`74.68 kW/rack`** (vs DTC liquid cooling stable through `120-130 kW/rack`) | Exact nonlinear equilibrium solver + Lean 4 air-cooling wall theorem | Air convective resistance + hot-aisle recirculation cannot reject `>70 kW/rack` under exponential silicon leakage |

## Reusable Verified Primitives (For Other Problems)
- **`SmithPredictorRCThermalMPC`**: 2-node Cauer/Foster RK4 thermal-RC + exponential leakage receding-horizon controller with CDU-outlet Smith-predictor feed-forward ($T_{\text{cool,pred}} = \max(T_{\text{cool,in}}, T_{\text{cool,out}})$) and exact $O(N)$ closed-form rack breaker-cap conservation (`cooling-liquid-thermal-throttling/controllers.py:ThermoMPCNVL72Controller`, `solve_uniform_rack_cap_clock`; `proofs.lean`, Theorems 1, 2, 4, 5).
- **`PhaseStaggerSlewGuard`**: $G$-group tray-aligned micro-batch GEMM ramp staggering cutting synchronized All-Reduce $\to$ GEMM peak $dP/dt$ by exact factor $G\times$ (`5.42×–7.22×` filtered) at `<2%` step-time overhead (`cooling-liquid-thermal-throttling/rack_physics.py:simulate_electrical_ramp_transient`, `controllers.py:ThermoMPCPhaseStaggerController`; `proofs.lean`, Theorem 6).
- **`LeakageSaddleNodeSolver`**: Exact bisection solver for nonlinear steady-state thermal equilibrium $T_j = T_{\text{in}} + R_{\text{tot}}(P_{\text{nl}} + P_{\text{leak},0} e^{\beta_T(T_j - T_{\text{ref}})})$ detecting saddle-node thermal runaway bifurcations (`cooling-liquid-thermal-throttling/rack_physics.py:steady_state_rc_temp_with_leakage`; `proofs.lean`, Theorem 8).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Uncapped max-clock execution relying on reactive hardware PROCHOT (`85 C -> 0.40x` clock clamp until `79 C` release) across a 72-GPU synchronous training rack.
  - **`breaks_at`:** TIM/manifold resistance tail (`R_tot = 0.032–0.034 K/W` on 3 top-manifold GPUs) breaches `85 C` (`86.15 C`), triggering **231 PROCHOT events** and turning 1 throttled GPU into a **2.50× synchronous barrier straggler** for all 72 GPUs, while synchronized GEMM bursts surge to `133.97 kW` (**1,216 breaker violations** `> 120 kW`) and `23.221 kW/ms` slew rate.
  - **`salvage`:** Hardware PROCHOT remains a necessary last-resort silicon safety fuse; per-GPU telemetry identifies the top-8 thermally critical GPUs for predictive screening.
  - **`closeness`:** Avoided completely by `ThermoMPC-NVL72` (`T_target = 82 C`, `0` PROCHOT, `0` cap violations) or asynchronous training steps without a 72-GPU tight barrier.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Uniform static conservative power capping (`nvidia-smi -pl 680W`) sized so worst-case hot-spot GPUs never approach `85 C` even under worst-case summer coolant inlet.
  - **`breaks_at`:** Permanently underclocks all 72 GPUs to `65.96 kW` peak (`max T_j = 58.28 C`), wasting **26.43% steady-state TFLOPS** vs `ThermoMPC-NVL72` (`87.54` vs `118.98 PFLOPS`) and idling `~58 kW` of paid rack power capacity.
  - **`salvage`:** Exact clock-from-power inversion `invert_clock_for_power` and guaranteed zero PROCHOT / zero breaker violations.
  - **`closeness`:** Acceptable only when datacenter power is severely oversubscribed below `70 kW/rack`; revived for 120 kW racks by replacing static caps with dynamic `ThermoMPC-NVL72` iso-pace water-filling.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Delay-blind reactive thermal PI controller regulating rack clock from delayed manifold coolant-inlet telemetry (`T_cool_in`) without compensating for pipe transport delay `tau_delay`.
  - **`breaks_at`:** At realistic liquid-cooling manifold transport delays (`tau_delay = 8–12 s`, `tau_coolant = 45 s`), delay phase lag drives sustained **thermal limit-cycle oscillation** (`28.01 C` step-peak swing at `8 s`, `33.13 C` at `12 s`) and **7 PROCHOT crossings**, whereas Smith-predictor `ThermoMPC-NVL72` holds swing `<= 1.18 C` and `0` PROCHOT.
  - **`salvage`:** Discrete-time telemetry polling loop and instantaneous $O(N)$ rack breaker-cap clamp (`0` cap violations).
  - **`closeness`:** Stabilizable only by lowering feedback gain so far that thermal overshoot worsens, or by adding the Smith-predictor CDU-outlet feed-forward (`max(T_cool_in, T_cool_out)`).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Extrapolating dense 1U/2U air cooling (`R_air = 0.062 K/W`, `0.1925 K/kW` hot-aisle recirculation) to `70–120 kW/rack` NVL72 power densities.
  - **`breaks_at`:** Breaches `85 C` PROCHOT at **`63.27 kW/rack`** and loses all stable thermal equilibria (exact saddle-node exponential leakage thermal runaway) at **`74.68 kW/rack`**.
  - **`salvage`:** `LeakageSaddleNodeSolver` and steady-state RC budget bound (`Theorem 1` & `Theorem 8`) generalize directly to any cold-plate or two-phase cooling technology.
  - **`closeness`:** Air cooling works only below `~60 kW/rack` (or with `>= 2x` lower rack density); `>= 80–120 kW/rack` requires direct-to-chip liquid or immersion cooling.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `ThermoMPC-NVL72 + PhaseStagger-SlewGuard` with elastic micro-batch load rebalancing (assigning `k - 1` micro-batches to TIM-degraded hot-spot GPUs and `k + 1` to cool GPUs) to recover the remaining `~3%` bottleneck clock margin without increasing step time.
- [ ] Couple rack-level `ThermoMPC-NVL72` with `energy-carbon-aware-fleet-sched/` (`CarbonShift-HystOpt`) and CDU pump-speed variable-flow optimization (trading pump watts against cold-plate $R_{cf}(\dot{m})$).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.3.3:** `[Empirical Note — Promising]` `ThermoMPC-NVL72 + PhaseStagger-SlewGuard` eliminates 100% of 72-GPU PROCHOT straggler cascades (`231 -> 0` events, `2.50x -> 1.00x`) and 120 kW breaker violations (`1,216 -> 0`), cuts All-Reduce $\to$ GEMM peak ramp $dP/dt$ **6.15×** (`23.22 -> 3.77 kW/ms`), and raises effective rack goodput/watt **+17.63%** (`1,062.8 -> 1,250.2 TFLOPS/kW`) with 8 Lean 4.36.0 core proofs (`cooling-liquid-thermal-throttling/`).
- **Section 5.3.3:** `[Empirical Note — Not Promising / Falsified]` Reactive hardware PROCHOT (`2.50x` synchronous barrier straggler cascade + `1,216` breaker trips), static conservative `680 W/GPU` capping (`26.43%` wasted steady-state TFLOPS), delay-blind coolant-loop PID (`28.01–33.13 C` thermal limit-cycle oscillation at `tau_delay = 8–12 s`), and air-cooling extrapolation past `70 kW/rack` (`85 C` breach at `63.27 kW`, saddle-node runaway at `74.68 kW`) are empirically falsified and machine-checked in Lean 4.36.0 (`cooling-liquid-thermal-throttling/proofs.lean`).
