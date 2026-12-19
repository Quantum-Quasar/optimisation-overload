# Optimal Amax-History Window & Hysteresis Margin Controller for FP8 Delayed Scaling in MoE Training

Eliminates FP8-E4M3 overflow/NaN spikes during bursty Mixture-of-Experts (MoE) training without suffering stale-window or static-margin subnormal underflow.

## Pathways Tested
- **Novel Algorithm 1 (`Hysteresis-Amax-Window-Controller`)**: $W=16$ asymmetric attack/decay hysteresis controller with volatility-adaptive safety margin.
- **Novel Algorithm 2 (`MoE-Router-Aware-Predictive-FP8-Scaler`)**: Pre-GEMM router token-load feed-forward `amax` predictor fused with tight hysteresis tracking.
- **Dead End D1 (`Window1-ZeroMargin-Naive`)**: $W=1$, zero margin (`scale = 448 / amax_{t-1}`).
- **Dead End D2 (`LongWindow-256-StaleMax`)**: $W=256$ pure max history with no decay.
- **Dead End D3 (`Static-LargeMargin-4bit`)**: Static 4-bit ($16\times$) safety margin.

## Reproduction
```bash
python3 fp8-delayed-scaling-amax-hist/verify.py
pytest -q fp8-delayed-scaling-amax-hist/
/usr/bin/lean fp8-delayed-scaling-amax-hist/proofs.lean
```
