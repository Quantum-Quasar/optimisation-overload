# `immersion-two-phase-cooling-opt`

**Two-Phase Liquid Immersion Cooling CHF Thermal-Aware Workload Placement & Pump-Power Pareto Optimization**

## Problem Statement
In two-phase dielectric immersion tanks (Fluorinert/Opteon class), vertically stacked GPU blades share convective vapor chimneys. Boiling vapor from lower blades blanks upper blades, degrading their local Critical Heat Flux (CHF). Thermal-blind workload placement pushes upper-chimney GPUs to the edge of film-boiling burnout (`98.95%` CHF utilization), forcing operators either to overpump circulation loops (suffering cubic $f^3$ pump power penalties) or to reactively throttle GPUs (causing synchronous AllReduce straggler slowdowns).

## Pathways & Headline Quantitative Results (16-GPU 4×4 Immersion Tank, 12.55 kW IT)

| Pathway | Verdict | Max CHF Ratio | Margin Violations | Pump Power (W) | Total Cooling (W) | pPUE | Sync Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Algo 1: `VaporPlume-CHFAware-Placer`** | `[PROMISING]` | `0.7418` | `0` | `1200.00` | `2753.60` | `1.2194` | `1.0000x` |
| **Algo 2: `SubcoolFlow-Pareto-Optimizer`** | `[PROMISING]` | `0.8000` | `0` | `235.65` | `1706.89` | `1.1360` | `1.0000x` |
| **F1: `Uniform-CHF-Blind-BinPack`** | `[NOT PROMISING]` | `0.9895` | `4` | `1200.00` | `2753.60` | `1.2194` | `1.0000x` (unsafe) |
| **F2: `Fixed-MaxFlow-Overpump`** | `[NOT PROMISING]` | `0.7681` | `0` | `6998.40` | `9907.40` | `1.7894` | `1.0000x` |
| **F3: `Reactive-TDP-ThrottleOnly`** | `[NOT PROMISING]` | `0.8000` | `0` | `1200.00` | `2655.69` | `1.2279` | `0.8085x` (-19.15%) |

- **Algo 1** eliminates all 4 CHF safety-margin violations (`0.9895 -> 0.7418` max CHF ratio) at nominal flow with zero throughput loss.
- **Algo 2** jointly optimizes circulation flow (`f* = 0.5813`) and condenser subcooling (`5.45°C`) along a 440-point non-dominated Pareto frontier, cutting total cooling power by **82.77%** and pump power by **29.70x** vs F2 overpumping (`pPUE 1.7894 -> 1.1360`).

## Reproduction
```bash
/usr/bin/lean immersion-two-phase-cooling-opt/proofs.lean
python3 immersion-two-phase-cooling-opt/verify.py
pytest -q immersion-two-phase-cooling-opt/
```
