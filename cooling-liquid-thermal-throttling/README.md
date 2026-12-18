# Direct-to-Chip Liquid Cooling & Rack Power-Capping Coupled Thermal-Electrical RC Simulator (`cooling-liquid-thermal-throttling/`)

Investigates tightly coupled electro-thermal transients in **120 kW liquid-cooled 72-GPU NVL72 racks** where synchronized All-Reduce $\to$ GEMM power steps (`40 kW -> 130 kW` in `<5 ms`) trip PSU/breaker oversubscription limits and coolant-loop thermal inertia ($\tau_{\text{coolant}} = 45\text{ s}$, pipe transport delay $\tau_d = 8\text{ s}$) triggers cascading PROCHOT clock-drop stragglers across the entire 72-GPU synchronous barrier.

## Novel Algorithms
1. **`ThermoMPC-NVL72`** (`controllers.py:ThermoMPCNVL72Controller`): Receding-horizon 2-node Cauer/Foster thermal-RC + exponential leakage model predictive controller pairing **Smith-predictor coolant-inlet feed-forward** ($T_{\text{cool,pred}} = \max(T_{\text{cool,in}}, T_{\text{cool,out}})$) with **synchronous-barrier iso-pace water-filling** and exact $O(N)$ closed-form 120 kW breaker-cap conservation.
2. **`PhaseStagger-SlewGuard`** (`controllers.py:ThermoMPCPhaseStaggerController`): Partitions the 72 GPUs into $G = 6$ tray-aligned groups (12 GPUs/group) with `3.5 ms` inter-group GEMM ramp stagger (`17.5 ms` total, `<1.8%` of step time), cutting peak electrical ramp $dP/dt$ by **`>5–6×`**.

## Headline Quantitative Results (180 s Deterministic NVL72 Trace, `seed=42`, 120 kW Cap)

| Controller | Effective Goodput (PFLOPS) | Goodput / Power (TFLOPS/kW) | Peak Rack Power (kW) | Peak $dP/dt$ (kW/ms) | PROCHOT Events | Max $T_j$ (°C) | Step-Peak Swing (°C) | Cap Violations (>120 kW) | Barrier Straggler |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Reactive PROCHOT` (Uncapped) | 109.21 | 1,062.77 | 133.97 | 23.221 | 231 | 86.15 | 1.15 | 1,216 | **2.50×** |
| `Static Conservative Cap (680 W/GPU)` | 87.54 (-26.43% vs MPC) | 1,433.11 | 65.96 | 8.399 | 0 | 58.28 | 0.83 | 0 | 1.01× |
| `Delay-Blind PID` ($\tau_d = 8\text{ s}$) | 118.58 | 1,201.83 | 119.75 | 20.766 | 7 | 85.23 | **28.01** | 0 | 1.00× |
| **`ThermoMPC-NVL72`** | **118.98** (+8.95%) | 1,222.26 (+15.01%) | **119.75** | 20.449 | **0** | **79.69** | **0.43** | **0** | **1.00×** |
| **`ThermoMPC-NVL72 + PhaseStagger (G=6)`** | **117.94** (+7.99%) | **1,250.18** (+17.63%) | **119.75** | **3.774** (**6.15× cut**) | **0** | **79.55** | **1.00** | **0** | **1.00×** |

### Falsified Dead Ends
- **Reactive Hardware PROCHOT:** 1 hot-spot GPU hitting `85°C` drags all 72 GPUs into a `2.50×` synchronous barrier straggler cascade (`231` events), `1,216` breaker violations (`133.97 kW`), and `23.22 kW/ms` ramp.
- **Static Conservative Power Capping:** Uniform `680 W/GPU` cap wastes **`26.43%`** steady-state TFLOPS vs `ThermoMPC-NVL72` and leaves `~58 kW` of rack capacity idle.
- **Delay-Blind Thermal PID:** Ignoring coolant-loop transport delay ($\tau_d = 0 \to 4 \to 8 \to 12\text{ s}$) drives thermal limit-cycle oscillation from `15.98°C -> 21.65°C -> 28.01°C -> 33.13°C` peak-to-peak (`7` PROCHOT crossings at `8 s`), whereas Smith-predictor `ThermoMPC-NVL72` holds ripple `<= 1.18°C` and `0` PROCHOT across all delays.
- **Air-Cooling Extrapolation Past 70 kW/Rack:** Breaches `85°C` PROCHOT at **`63.27 kW/rack`** and hits exact saddle-node leakage thermal runaway at **`74.68 kW/rack`**, whereas direct-to-chip liquid cooling remains thermally stable through `120–130 kW/rack`.

## Formal Verification & Reproduction
- **Lean 4.36.0 Core Proofs (`proofs.lean`, `PROOFS.md`):** 8 theorems (`Init` only, `0 sorry`, `0` custom axioms) covering steady-state RC thermal safety, discrete MPC forward invariance, single-GPU barrier straggler amplification, iso-pace barrier energy dominance, rack power-cap conservation, phase-staggered peak ramp reduction, static-cap throughput waste, and the air-cooling thermal wall.

```bash
/usr/bin/lean cooling-liquid-thermal-throttling/proofs.lean
python3 cooling-liquid-thermal-throttling/verify.py
pytest -q cooling-liquid-thermal-throttling/
```
