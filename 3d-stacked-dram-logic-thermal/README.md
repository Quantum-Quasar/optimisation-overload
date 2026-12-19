# 3D Hybrid-Bonded Logic-on-HBM Thermal-Aware Dataflow & Throttling Mitigation

Models a 2-tier 3D Cu-Cu hybrid-bonded stack ($4 \times 4$ logic tiles bonded directly onto $4 \times 4$ HBM4 DRAM banks with $T_{\text{DRAM,max}} = 85.0^\circ\text{C}$) using an exact 32-node FP64 RC thermal conductance network ($G T = P + G_{\text{amb}} T_{\text{amb}}$).

## Pathways & Headline Results (`34 W/tile` active, `T_amb = 40 °C`)

| Pathway | Verdict | Peak DRAM Temp (°C) | Thermal Violations | Sustained TFLOP/s | Efficiency (TFLOP/s/W) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`ThermalAware-Checkerboard-Dataflow`** | `[PROMISING]` | **77.27** | **0** | **307.20** (`f=1.0`) | — | `-13.01 °C` cooler than Contiguous (`90.28 °C`), exact FP64 GEMM parity (`0.0` err) |
| **`Predictive-Thermal-DVFS-Control`** (on Contiguous) | `[PROMISING]` | **84.50** | **0** | **292.65** (`f*=0.9526`) | **1.0218** | `+7.54%` sustained TFLOP/s & `+2.43%` TFLOP/s/W vs Reactive Bang-Bang |
| `Contiguous-Hotspot-RowMajor-Dataflow` | `[NOT PROMISING]` | 90.28 | Steady violation (`+5.28 °C`) | Throttled | Degraded | Exceeds `85 °C` DRAM retention ceiling, triggers `2×` refresh overhead |
| `Reactive-BangBang-Thermal-Throttle` (`1.0 / 0.45`) | `[NOT PROMISING]` | 85.24 | 10 | 272.13 | 0.9976 | Cubic power waste ($P \propto f^3$, Jensen penalty) + refresh stalls |

## Reproduction

```bash
/usr/bin/lean 3d-stacked-dram-logic-thermal/proofs.lean
python3 3d-stacked-dram-logic-thermal/verify.py
pytest -q 3d-stacked-dram-logic-thermal/tests/
```
