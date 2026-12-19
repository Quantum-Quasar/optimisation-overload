# `tactile-visuomotor-sensor-fusion/`

High-frequency 1 kHz tactile + 60 Hz delayed-vision asynchronous sensor-fusion state estimation for dexterous robotic manipulation.

## Problem Statement
Dexterous in-hand manipulation combines a **1 kHz** visuotactile/force-torque array (1 ms latency, immediate local slip observability, drifting contact-kinematics bias) with a **60 Hz** RGB-D vision pose estimator (33 ms pipeline latency, drift-free global pose). Downsampling tactile to 60 Hz creates a 17 ms blind window that misses incipient slip (`33.3%` grasp drops), fusing delayed vision directly at time $t$ injects a `9.18 mm` phase-lag RMSE, and tactile-only integration drifts to `61.26 mm` RMSE.

## Tested Pathways
- **Novel Algorithm 1 (`DelayComp-ESKF-1kHz`)**: Ring-buffered 1 kHz tactile ESKF with exact Joseph-form 60 Hz delayed-vision update at $t - \tau_v$ and forward replay over the 34-frame buffer.
- **Novel Algorithm 2 (`SlipInfo-Adaptive-Fuse`)**: Extends `DelayComp-ESKF-1kHz` with 1 kHz incipient-slip force-ratio residual gating (`1.00 ms` slip detection, adaptive tactile information weighting, `0.0%` grasp drops).
- **F1 (`Sync-60Hz-Downsampled`)**: Downsamples 1 kHz tactile to 60 Hz vision clock.
- **F2 (`Naive-Async-NoDelayComp`)**: Applies 33 ms delayed vision measurements directly at current time $t$.
- **F3 (`Tactile-Only-DeadReckoning`)**: Integrates 1 kHz tactile velocity without 60 Hz vision anchoring.

## Headline Quantitative Results (6 Episodes x 1.2 s @ 1 kHz, `seed=2026`)
| Pathway | Pose RMSE (mm) | Max Error (mm) | Slip Detect Latency (ms) | Grasp Drop Rate |
| :--- | :---: | :---: | :---: | :---: |
| **`DelayComp-ESKF-1kHz` (Algo 1)** | **1.665** | **3.949** | 3.00 | **0.000** |
| **`SlipInfo-Adaptive-Fuse` (Algo 2)** | **1.664** | **3.950** | **1.00** | **0.000** |
| `Sync-60Hz-Downsampled` (F1) | 9.048 | 15.720 | 7.00 | 0.333 |
| `Naive-Async-NoDelayComp` (F2) | 9.175 | 15.263 | 3.00 | 0.000 |
| `Tactile-Only-DeadReckoning` (F3) | 61.255 | 132.877 | 3.00 | 0.000 |

## Reproduction
```bash
/usr/bin/lean tactile-visuomotor-sensor-fusion/proofs.lean
python3 tactile-visuomotor-sensor-fusion/verify.py
pytest -q tactile-visuomotor-sensor-fusion/tests/
```
