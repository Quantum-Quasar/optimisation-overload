# `carbon-aware-inter-region-train`

Bandwidth-aware, checkpoint-free geo-distributed DiLoCo follow-the-renewables training across 5 continents (`US-West`, `EU-North`, `SA-Brazil`, `AP-Australia`, `AF-Kenya`) with exact carbon-intensity bounds.

## Problem Statement
Geo-distributed 70B-parameter training across 5 continents can chase low-carbon solar/wind/hydro windows, but naive checkpoint migration pauses training for $>10\%$ of the week transferring 1.12 TB AdamW states across 8–24 Gbps WAN links, while synchronous intercontinental AllReduce collapses MFU below `1%`.

## Pathways Tested
- **Algo 1 (`CarbonBound-DiLoCo-Waterfill`) `[PROMISING]`**: Hourly waterfilling of 512 active GPUs onto the cleanest continental islands with 0 GB checkpoint migration and FP8 pseudo-gradient outer sync every $H=500$ inner steps.
- **Algo 2 (`BW-Adaptive-Async-OuterSync`) `[PROMISING]`**: Dynamically adapts DiLoCo inner horizon $H(B, \text{RTT})$ and 50% sparse-FP8 outer sync to live WAN bandwidth so comm overhead stays $\le 4.5\%$.
- **F1 (`Checkpoint-Migrate-FollowSun`) `[NOT PROMISING]`**: Pauses training and migrates full 1.12 TB FP32+AdamW checkpoints whenever a cleaner region opens.
- **F2 (`Geo-Sync-AllReduce-DDP`) `[NOT PROMISING]`**: Step-by-step synchronous 5-continent BF16 Ring-AllReduce.

## Headline Quantitative Results (168h 5-Continent Trace, 70B Model, 512 Active GPUs, Seed `20261218`)

| Method | Carbon / Useful GPU-hr | Effective MFU | Comm Overhead | Migration Downtime | Total WAN Traffic | Useful GPU-hrs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BW-Adaptive-Async-OuterSync` (Algo 2) | **51.08 gCO2** (-71.5% vs static) | **49.66%** | **4.50%** | **0.00 h** | **52.97 TB** | **82,149.0** |
| `CarbonBound-DiLoCo-Waterfill` (Algo 1) | **52.17 gCO2** (-70.9% vs static) | 47.25% | 9.13% | **0.00 h** | 102.59 TB | 78,165.5 |
| `Checkpoint-Migrate-FollowSun` (F1) | 52.23 gCO2 | 46.47% | 10.63% | 17.86 h | 54.88 TB | 76,870.6 |
| `Geo-Sync-AllReduce-DDP` (F2) | 3,700.11 gCO2 (72.4x worse) | 0.55% | 98.95% | 0.00 h | 1,184.42 TB | 902.4 |
| `Static-SingleRegion-AP` (Ref) | 179.03 gCO2 | 52.00% | 0.00% | 0.00 h | 0.00 TB | 86,016.0 |

- **Lean 4 Proofs:** 9 theorems verified in pure Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms).

## Reproduction
```bash
/usr/bin/lean carbon-aware-inter-region-train/proofs.lean
python3 carbon-aware-inter-region-train/verify.py
pytest -q carbon-aware-inter-region-train/
```
