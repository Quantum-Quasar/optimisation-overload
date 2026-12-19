# 77K Liquid-Nitrogen Cryo-CMOS SRAM & Tensor-Core Near-Threshold Voltage Scaling (`cryo-cmos-77k-sram-voltage-opt`)

## Problem Statement
Cooling CMOS tensor accelerators to $77\,\text{K}$ (liquid nitrogen) steepens subthreshold swing ($75 \to 22\,\text{mV/dec}$), suppresses leakage by $>10^3\times$, and boosts carrier mobility ($2.1\times$), **but** incurs a practical refrigeration wall-plug multiplier of $11.34\times$ ($\text{COP}_{\text{real}} = 0.0967$ at $\eta_{\text{cryo}} = 0.28$). This lab co-optimizes dual-rail tensor/SRAM voltages and certifies the exact COP Pareto frontier where 77K Cryo-CMOS beats liquid-cooled 300K CMOS on **wall-plug** energy per MAC.

## Pathways & Headline Results
| Pathway | Verdict | Wall-Plug Energy (fJ/MAC) | Throughput (TMAC/s) | Key Mechanism |
| :--- | :--- | ---: | ---: | :--- |
| **Baseline-300K-CMOS** | Reference | 735.70 | 90.84 | 300K liquid-cooled ($\text{PUE}=1.15$, $V_{dd}=0.75\text{V}$) |
| **Algo1: DualRail-CryoNTV-CoOpt** | `[PROMISING]` | **561.85 (-23.63%)** | **147.38 (1.62x)** | Vt-retuned 77K ($0.15\text{V}$), $V_{dd,t}=0.418\text{V}$, $V_{dd,s}=0.400\text{V}$ (assist) |
| **Algo2: COP-Pareto-ThermalIsoPower-Allocator** | `[PROMISING]` | 128-pt frontier | 35–200+ TMAC/s | Joint $(T, V_{dd})$ Pareto + exact $\text{COP}^*=0.0722$ breakeven |
| **F1: SingleRail-77K-StdVt** | `[NOT PROMISING]` | 1156.94 (+57.26%) | — | Unretuned $V_{th}=0.37\text{V}$ + $0.55\text{V}$ SRAM lock fails wall-plug breakeven |
| **F2: SubThreshold-OverScale** | `[NOT PROMISING]` | 47810.19 (65.0x) | 1.07 | $0.145\text{V}$ delay collapse lets 4.5W cryostat leak dominate |
| **F3: Naive-Carnot-COP-Budgeting** | `[NOT PROMISING]` | 2.91x underest. | — | Ideal Carnot predicts 28.44W vs actual 82.80W wall power |

## Reproduction
```bash
/usr/bin/lean cryo-cmos-77k-sram-voltage-opt/proofs.lean
python3 cryo-cmos-77k-sram-voltage-opt/verify.py
pytest -q cryo-cmos-77k-sram-voltage-opt/
```
