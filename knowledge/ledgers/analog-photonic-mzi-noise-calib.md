# Ledger: Photonic MZI Thermal-Drift Calibration & Mixed-Signal ADC/DAC Bit-Budget Co-Design
- **Directory:** `analog-photonic-mzi-noise-calib/`
- **Audit Section(s):** Wave 27 — Photonic MZI Thermal-Drift Calibration & Mixed-Signal ADC/DAC Co-Design
- **Verification Contract:** `python3 analog-photonic-mzi-noise-calib/verify.py` (`PASS`)
- **Last Updated:** Wave 27 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ThermoTrack-MZI`** (Closed-Loop Orthogonal-Probe Damped Gauss-Newton Calibration + Crosstalk Inversion) | `[PROMISING]` | Cuts Clements $N=8$ (`28` MZIs) unitary rel error `65.71% -> 0.19%` at $\Delta T = 3\text{ K}$ (`+50.72 dB` SQNR, `118,015×` MSE red) and `101.03% -> 0.18%` at $\Delta T = 5\text{ K}$ (`311,387×` MSE red) at `0.80%` pilot duty | Exact ideal Clements FP64 parity (`4.996e-16 < 1e-12`); calibrated residual bounded by PD noise (`1e-3`) | Requires thermal drift timescale ($\sim\text{ms}$) $\gg$ pilot probe period ($\sim\mu\text{s}$) and known/identified crosstalk matrix $C_{\text{xtalk}}$ |
| **`BitBudget-CoOpt`** (Noise-Floor-Matched Asymmetric ADC/DAC & Array-Size Co-Optimizer) | `[PROMISING]` | Asymmetric `(b_dac=8, b_adc=6)` achieves **`0.0770 pJ/MAC`** ($N=64$) and **`0.0485 pJ/MAC`** ($N=128$) at `30.17 dB` SQNR (`4.55×–7.22×` vs digital FP8, `14.29×` vs FP16, `21.45×` vs 12-bit ADC) | Exact discrete Pareto optimum + Lean 4 energy/noise bounds | Requires array size $N \ge 64$ for peripheral amortization and post-calibration analog ENOB $\ge 7.0$ |
| **`OpenLoop-Uncalibrated-MZI`** (Static Clements Mesh under $\Delta T = 3\text{--}5\text{ K}$) | `[NOT PROMISING]` | Unitary rel error explodes to `65.71%` (`3.65 dB` SQNR) at $\Delta T = 3\text{ K}$ and `101.03%` (`-0.09 dB`) at $\Delta T = 5\text{ K}$ | Exact numerical simulation + Lean 4 linear depth bound | Thermo-optic phase shifts accumulate multiplicatively across all $N$ cascaded MZI stages |
| **`OverProvisioned-12bit/14bit-ADC`** (High-Precision Walden-FoM ADC on 7-bit ENOB Core) | `[NOT PROMISING]` | Energy blows up to `1.6520 pJ/MAC` (`21.45×` worse, 12-bit) and `6.4520 pJ/MAC` (`83.79×` worse, 14-bit) for only `+6.23 dB` total SQNR (`0.00 dB` from 12b to 14b) | Exact analytical + Lean 4 $2^{\Delta b}$ penalty proof | Walden-FoM ADC energy doubles per bit while analog noise floor caps SQNR gain |
| **`Naive-4bit-SmallArray-N8`** (Symmetric 4-bit Quantization on $N=8$ Array) | `[NOT PROMISING]` | Collapses SQNR to `16.27 dB` (`-13.73 dB` below `30 dB` target) while weak $1/8$ amortization yields `0.0860 pJ/MAC` (worse than $N=64$ optimal `0.0770 pJ/MAC`) | Exact analytical evaluation | Both under-provisioned in bit accuracy and under-amortized in array dimension $N$ |

## Reusable Verified Primitives (For Other Problems)
- **`Clements-Exact-Unitary-Decomp` (`analog-photonic-mzi-noise-calib/simulator.py`: `clements_decompose`, `clements_reconstruct`)**: Exact $N \times N$ unitary decomposition into $N(N-1)/2$ forward `mzi_2x2` gates + diagonal phase screen with `4.996e-16` FP64 parity (`clements_mzi_count_exact` proved in Lean 4).
- **`ThermoTrack-Crosstalk-GN` (`analog-photonic-mzi-noise-calib/simulator.py`: `thermotrack_mzi_calibrate`)**: Closed-loop DFT-probe damped Gauss-Newton solver with $C_{\text{xtalk}}^{-1}$ pre-distortion achieving `>10^5×` MSE suppression (`pilot_calibration_quadratic_mse_suppression` proved in Lean 4).
- **`NoiseFloor-Matched-BitBudget-Bounds` (`analog-photonic-mzi-noise-calib/proofs.lean`: `adc_overprovisioning_penalty`, `noise_floor_matched_diminishing_returns`, `sub_pj_mac_feasibility_criterion`)**: Reusable Lean 4 bounds for mixed-signal ADC/DAC co-design on any analog/photonic/RRAM crossbar accelerator.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Open-loop static programming of a Clements silicon-photonic MZI mesh without closed-loop thermal tracking or crosstalk cancellation.
  - **`breaks_at`:** Temperature excursion $\Delta T \ge 3.0\text{ K}$ on an $N = 8$ (`28`-MZI) silicon mesh ($\frac{dn}{dT} = 1.86 \times 10^{-4}\ \text{K}^{-1}$, `8%` crosstalk): unitary relative error reaches `65.71%` (`3.65 dB` SQNR) at `3 K` and `101.03%` (`-0.09 dB`) at `5 K`.
  - **`salvage`:** Exact Clements decomposition remains the optimal minimal-depth ($D = N$) unitary parameterization once paired with closed-loop `ThermoTrack-MZI`.
  - **`closeness`:** Open-loop only survives under active TEC temperature stabilization holding $|\Delta T| < 0.02\text{ K}$ (which consumes watt-scale cooling power, destroying sub-pJ/MAC efficiency) or athermal SiN/MEMS phase shifters.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Pairing high-precision 12-bit or 14-bit Walden-FoM ADCs (`25 fJ/conv-step`) with a 7-bit ENOB photonic/analog core to "eliminate quantization error."
  - **`breaks_at`:** $b_{\text{ADC}} \ge 12$ at $N = 64$: ADC energy explodes to `1.6520 pJ/MAC` (`21.45×` higher than `BitBudget-CoOpt`, `4.72×` worse than digital FP8) at 12-bit and `6.4520 pJ/MAC` (`83.79×` worse) at 14-bit, while 12-bit $\to$ 14-bit yields **`0.00 dB`** additional SQNR due to the 7-bit analog noise floor.
  - **`salvage`:** Walden-FoM scaling applies cleanly down to $b_{\text{ADC}} = 6\text{--}7$ bits, where ADC energy is amortized to `< 50 fJ/MAC` at $N \ge 64$.
  - **`closeness`:** Only justified if intrinsic analog ENOB exceeds `11+` bits AND array size scales to $N \ge 1024$ (which is currently blocked by optical insertion loss).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Aggressive symmetric 4-bit quantization (`b_dac = 4, b_adc = 4`) on a small $N = 8$ photonic array to minimize converter complexity.
  - **`breaks_at`:** `N = 8, b_d = b_a = 4`: end-to-end SQNR collapses to `16.27 dB` (`13.73 dB` below the `30 dB` accuracy floor), while weak $1/8$ amortization yields `0.0860 pJ/MAC` — strictly dominated in BOTH accuracy and energy by $N = 64, (b_d=8, b_a=6)$ (`0.0770 pJ/MAC`, `30.17 dB`).
  - **`salvage`:** 4-bit converters can be used in low-precision INT4 weight-only layers if paired with larger arrays ($N \ge 32$) and quantization-aware training (QAT).
  - **`closeness`:** Scaling to $N \ge 64$ with asymmetric `(b_dac=8, b_adc=6)` immediately restores `30.17 dB` SQNR at lower energy per MAC.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `ThermoTrack-MZI` to sparse low-rank Jacobian updates (`O(M)` per step via adjoint optical backpropagation) for $N \ge 32$ meshes (`496+` MZIs).
- [ ] Model optical insertion loss (`~0.1–0.2 dB/MZI`) to find the exact upper `breaks_at` on array size $N_{\max}$ where laser power overtakes $1/N$ ADC amortization gains.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 27 (Photonic MZI & Mixed-Signal Co-Design):** `[Empirical Note — Promising]` Closed-loop `ThermoTrack-MZI` calibration with crosstalk inversion cuts Clements $N=8$ thermal-drift error from `65.71% -> 0.19%` (`+50.72 dB`, `118,015×` MSE reduction at `0.80%` duty); paired with `BitBudget-CoOpt` asymmetric `(b_dac=8, b_adc=6)` allocation, photonic MVM reaches **`0.0770 pJ/MAC`** ($N=64$) and **`0.0485 pJ/MAC`** ($N=128$) at `30.17 dB` SQNR (`4.55×–7.22×` lower energy than digital 4nm FP8).
- **Wave 27 (Photonic MZI & Mixed-Signal Co-Design):** `[Empirical Note — Not Promising / Falsified]` Open-loop MZI meshes collapse to `3.65 dB` (`65.71%` err) at $\Delta T = 3\text{ K}$; 12–14 bit ADCs blow up energy `21.45×–83.79×` (`1.65–6.45 pJ/MAC`) against a 7-bit analog floor; naive 4-bit $N=8$ arrays fail both SQNR (`16.27 dB`) and energy (`0.0860 pJ/MAC`).
