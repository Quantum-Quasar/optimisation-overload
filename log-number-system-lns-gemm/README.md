# LNS Multiplier-Free Mitchell-Corrected GEMM & Hardware Roofline (`log-number-system-lns-gemm`)

## Problem Statement
Replacing $O(B^2)$ hardware multipliers with $O(B)$ Logarithmic Number System (LNS) adders promises $>2\times$ energy efficiency, but naive LNS fails in two ways:
1. Uncorrected Mitchell log approximation ($\log_2(1+m) \approx m$) injects a systematic one-sided bias ($-3.8\%$ average, $-11.11\%$ peak) that never averages out across $K$.
2. Pure log-domain accumulation via Gaussian log tables $\Phi_\pm(d)$ suffers catastrophic cancellation as $d \to 0$ and exponential $O(2^F)$ ROM area explosion per MAC lane.

## Algorithms Tested
- **Novel Algorithm 1 (`LNS-PiecewiseMitchell-LinAcc`):** 4-segment dyadic shift-add bias-corrected $\log_2$ (slopes `{1.25, 1.0, 0.875, 0.75}`, 0 multipliers) + log-domain addition + 32-entry $2^f$ shift-LUT into a linear accumulator.
- **Novel Algorithm 2 (`LNS-Hybrid-LogMul-CSA-Roofline`):** 8-bit/10-bit multiplier-free LNS-to-linear carry-save systolic array calibrated on a 4nm CMOS energy/area roofline.
- **Dead End D1 (`Raw-Mitchell-LNS-GEMM`):** Uncorrected Mitchell $\log_2(1+m) \approx m$.
- **Dead End D2 (`Pure-LNS-GaussianLog-Sub-Accum`):** Full log-domain $\Phi_+(d)/\Phi_-(d)$ LUT accumulation.

## Headline Results
- **At $K=1024$ (Positive GEMM):** `LNS-PiecewiseMitchell-LinAcc` achieves **0.0007** relative RMSE (bias `+0.0006`) vs `Raw-Mitchell` **0.0381** (bias `-0.0381`) — **55.28x lower RMSE**.
- **At $K=1024$ (Zero-Mean GEMM):** `LNS-PiecewiseMitchell-LinAcc` achieves **0.0098** relative RMSE vs `Pure-LNS-Phi` **0.3166** — **32.36x lower RMSE**.
- **4nm CMOS Roofline:** `LNS10-PWL4-LinAcc` delivers **16.67 TOPS/W** (`0.12 pJ/MAC`, `18.0 um^2`) vs `FP8-E4M3` **7.14 TOPS/W** (**2.33x**) and `PureLNS-F8-PhiROM` **4.76 TOPS/W** (`0.42 pJ/MAC`, `6144 ROM bits/MAC`).

## Reproduction
```bash
/usr/bin/lean log-number-system-lns-gemm/proofs.lean
python3 log-number-system-lns-gemm/verify.py
pytest -q log-number-system-lns-gemm/
```
