# RoCEv2 ECN/DCQCN Marking Threshold Tuning (`rocev2-pfc-ecn-dcqcn-tuning`)

## Problem Statement
In 400GbE and 800GbE lossless RoCEv2 AI clusters, $N:1$ incast bursts (MoE AllToAll, Parameter-Server aggregation) can fill switch egress buffers faster than one-RTT DCQCN Congestion Notification Packets (CNPs) can throttle senders. Setting ECN thresholds too high triggers Priority Flow Control (PFC) pause storms, Head-of-Line (HoL) blocking, and cyclic PFC deadlock; setting them too low starves bottleneck link utilization.

## Headline Results
| Scenario | Alg1 `BDP-DualSlope` (Util / p99 / PFC) | Alg2 `Predictive-Slope` (Util / p99 / PFC) | D1 `Late-High-Kmin` | D2 `HairTrigger-Low` | D3 `PFC-Only` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **400GbE 64:1 AllToAll** | 97.5% / 2069.9 KB / **0** | 97.5% / **1960.4 KB** / **0** | 540 PFC ticks (18.0%) | 85.9% util (-11.6 pp) | 40.7% PFC duty |
| **800GbE 128:1 MoE Incast** | 97.1% / 6021.4 KB / **0** | 97.0% / **5910.2 KB** / **0** | 782 PFC ticks (22.3%) | 86.2% util (-10.9 pp) | 42.4% PFC duty |
| **400GbE 48:1 ParamServer** | 97.6% / 1107.5 KB / **0** | 97.7% / **909.9 KB** / **0** | 349 PFC ticks (14.0%) | 87.3% util (-10.3 pp) | 39.5% PFC duty |

## Reproduction
```bash
/usr/bin/lean rocev2-pfc-ecn-dcqcn-tuning/proofs.lean
python3 rocev2-pfc-ecn-dcqcn-tuning/verify.py
pytest -q rocev2-pfc-ecn-dcqcn-tuning/
```
