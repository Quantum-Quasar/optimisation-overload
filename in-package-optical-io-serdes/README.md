# `in-package-optical-io-serdes` — Sub-1 pJ/bit In-Package Optical I/O vs 224G Copper SerDes Pareto Optimization

## Problem Statement
Scaling a coherent/all-to-all GPU domain to 1024 GPUs (14.4 Tbps/GPU = 14.7 Pbps aggregate bisection I/O) hits a severe power-reach wall: 224G PAM4 copper SerDes DSP equalization exceeds 8 pJ/bit at 1.5 m and requires active retimers beyond 1.6 m, while front-panel pluggable OSFP optics burn >14 pJ/bit (>200 kW of I/O power alone).

## Algorithms & Baselines Tested
- **Novel Algorithm 1 (`Pareto-Reach-Hybrid-Cu-Opt`):** Exact per-tier Pareto assignment choosing passive copper below the crossover reach (`<= 0.15 m`) and sub-1 pJ/bit in-package WDM optics above it (`0.0` optimality gap vs exhaustive $2^T$ search; `< 0.80 pJ/bit` domain average).
- **Novel Algorithm 2 (`Thermal-Adaptive-WDM-MRM-Opt`):** Adds dynamic laser/MRM thermal duty-cycling + clean-link FEC bypass (`BER <= 1e-15`), reaching `0.52–0.61 pJ/bit` (`< 9 kW` total 1024-GPU I/O power, `>= 1.20x` vs Alg 1, `>= 20x` vs D1/D2, `>= 1.45x` vs D3).
- **Dead End D1 (`All-Copper-224G-RetimerChain`):** Retimer chains on 12–20 m cross-rack links burn `> 200–400 kW` (`>= 20x` worse).
- **Dead End D2 (`Pluggable-OSFP-FrontPanel`):** Electrical host-trace + pluggable DSP burns `> 200 kW` (`~14.2 pJ/bit`, `>= 20x` worse).
- **Dead End D3 (`Unoptimized-FixedLaser-CPO-ShortReach`):** Forces fixed-bias CPO on 6–8 cm intra-tray links where passive copper is `> 2x` lower energy.

## Reproduction
```bash
python3 in-package-optical-io-serdes/verify.py
/usr/bin/lean in-package-optical-io-serdes/proofs.lean
pytest -q in-package-optical-io-serdes/
```
