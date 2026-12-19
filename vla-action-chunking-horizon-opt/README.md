# `vla-action-chunking-horizon-opt` — VLA Action-Chunking Horizon & Temporal Ensembling Latency vs Tracking Error

## Problem Statement
Vision-Language-Action (VLA) policies run at 5–15 Hz ($\tau_{\text{inf}} \approx 80\text{ ms} = 4$ ticks at 50 Hz) while robot low-level controllers require smooth 50 Hz action streams. Single-step querying ($S=1$) stalls the control loop, long open-loop chunks ($S=32$) drift severely under contact disturbances, and ignoring $\tau_{\text{inf}}$ latency introduces systematic phase lag.

This lab evaluates:
- **Novel Algorithm 1 (`RecedingHorizon-LatComp-ExpEnsemble`):** Stride $S=4$, horizon $H=16$ with latency-compensated index alignment and exponential temporal ensembling (`~4.0x` fewer VLM calls, `0` deadline stalls, lower jerk, `>1.8x` lower RMSE than D2/D3).
- **Novel Algorithm 2 (`AdaptiveHorizon-DriftTriggered`):** Dynamically stretches stride to $S_{\max}=10$ in smooth free-space and drops to $S_{\min}=4$ upon contact innovation (`>=5.0x` fewer VLM calls, `0` deadline stalls).
- **Dead End D1 (`SingleStep-H1-NoChunking`):** `>=100` deadline stalls over 200 ticks when $\tau_{\text{inf}} = 4 > S = 1$.
- **Dead End D2 (`OpenLoop-H32-NoOverlap`):** `>1.8x` worse tracking RMSE under contact disturbances.
- **Dead End D3 (`Uncompensated-Latency-Chunking`):** `>1.8x` worse tracking RMSE from 4-tick phase lag.

## Reproduction Commands
```bash
/usr/bin/lean vla-action-chunking-horizon-opt/proofs.lean
python3 vla-action-chunking-horizon-opt/verify.py
pytest -q vla-action-chunking-horizon-opt/
```
