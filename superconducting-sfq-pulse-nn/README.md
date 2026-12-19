# Superconducting SFQ / AQFP Pulse-Stream Neural Inference with JJ Jitter Bounds (`superconducting-sfq-pulse-nn`)

## Problem Statement
Superconducting Josephson-Junction (JJ) logic switches at attojoule-to-zeptojoule energies, **but** liquid-Helium ($4.2\,\text{K}$) cryocooling imposes a **$449.59\times$ wall-plug multiplier**, resistive RSFQ bias networks burn $22\times$ static power, unretimed pipelines accumulate $\sqrt{D}$ JJ timing jitter, and 300K-to-4.2K off-chip I/O leaks catastrophic heat. This lab co-optimizes AQFP pulse-stream MAC scheduling and certifies exact wall-plug Pareto & I/O reuse bounds against 300K 3nm CMOS (`55.0 fJ/MAC`).

## Pathways & Headline Results
| Pathway | Verdict | Wall-Plug Energy (fJ/MAC) | vs 300K CMOS (55 fJ) | JJ Timing BER | Key Mechanism |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Algo1: JitterBounded-AQFP-PulseMAC** | `[PROMISING]` | **21.82** | **2.52x better** | $<10^{-15}$ | Adiabatic AQFP ($4.0\,\text{GHz}$, $D=32$, $L=8$, $R=2048$), `512.0 GMAC/s` |
| **Algo2: CryoWallPlug-SFQ-Pareto-Router** | `[PROMISING]` | 7-pt frontier | $R^* = 610$ reuse | $\le 10^{-9}$ | Joint AQFP/ERSFQ Pareto frontier + exact 4.2K I/O reuse breakeven |
| **F1: StaticBiased-RSFQ-4K** | `[NOT PROMISING]` | 16991.70 | **308.94x worse** | $<10^{-15}$ | DC bias resistors ($22\times$ static) $\times 449.59\times$ cooling |
| **F2: Overclock-50GHz-D64-NoRetime** | `[NOT PROMISING]` | — | — | **0.0017 (FAIL)** | $\sqrt{64}\cdot\sigma_{\text{JJ}}$ jitter collapses 10 ps half-period margin |
| **F3: OffChip-WeightStream-R1** | `[NOT PROMISING]` | 28781.51 | **523.3x worse** | $<10^{-15}$ | Unamortized 300K$\to$4.2K I/O heat leak swamps AQFP compute |

## Reproduction
```bash
/usr/bin/lean superconducting-sfq-pulse-nn/proofs.lean
python3 superconducting-sfq-pulse-nn/verify.py
pytest -q superconducting-sfq-pulse-nn/
```
