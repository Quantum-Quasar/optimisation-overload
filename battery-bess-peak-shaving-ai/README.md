# `battery-bess-peak-shaving-ai`

**On-Site BESS + Demand-Response Peak Shaving for Bursty 100MW+ AI Campuses**

## Problem Statement
100MW+ AI training and inference campuses exhibit abrupt 25–42 MW power ramps (synchronous checkpoint restarts, collective barriers, diurnal serving bursts) that violate utility substation ramp-rate limits (`10 MW / 15-min`), inflate monthly peak demand charges (`$22,000/MW-month`), and risk forfeiting Demand-Response (DR) capacity credits during 3-hour grid curtailment events (`85 MW` cap against `128 MW` load).

## Pathways & Headline Quantitative Results (128 MW Peak AI Campus, 100 MWh / 45 MW LFP BESS)

| Pathway | Verdict | Peak Grid (MW) | Ramp Viol. | DR Viol. | Wear Cost ($/day) | Net Daily Cost ($) | Compute Retention |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Algo 1: `Lookahead-MPC-PeakShaver`** | `[PROMISING]` | `114.31` | `0` | `12` | `$4,120`–class | `$270,295.28` | `100.00%` |
| **Algo 2: `Coordinated-DR-DVFS-BESS`** | `[PROMISING]` | **`100.00`** | **`0`** | **`0`** | **`$7,203.78`** | **`$214,384.62`** | **`96.55%`** |
| **F1: `Myopic-Threshold-BESS`** | `[NOT PROMISING]` | `128.00` | `>0` | `12` | high | `$275,615.81` | `100.00%` |
| **F2: `No-BESS-Grid-Direct`** | `[NOT PROMISING]` | `128.00` | `32` (max `42 MW`) | `12` | `$0.00` | `$275,296.67` | `100.00%` |
| **F3: `OverCycled-Arbitrage-BESS`** | `[NOT PROMISING]` | high | `>0` | `>0` | **`$73,719.65`** (`10.23x`) | high | `100.00%` |

- **Algo 2 (`Coordinated-DR-DVFS-BESS`)** cuts peak grid demand by **21.88%** (`128.00 -> 100.00 MW`), eliminates all **32** ramp-rate violations and all **12** DR violations, cuts net daily cost by **22.13%** (`$60,912/day`), and retains **96.55%** daily AI compute throughput.

## Reproduction
```bash
/usr/bin/lean battery-bess-peak-shaving-ai/proofs.lean
python3 battery-bess-peak-shaving-ai/verify.py
pytest -q battery-bess-peak-shaving-ai/
```
