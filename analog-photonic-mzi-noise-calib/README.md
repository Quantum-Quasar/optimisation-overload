# `analog-photonic-mzi-noise-calib`: Photonic MZI Thermal-Drift Calibration & Mixed-Signal ADC/DAC Bit-Budget Co-Design

Silicon-photonic Mach-Zehnder Interferometer (MZI) meshes and analog crossbars promise light-speed matrix-vector multiplication, but face two fatal physical walls: (1) **thermo-optic phase drift and nearest-neighbor heater crosstalk** ($\frac{dn}{dT} = 1.86 \times 10^{-4}\ \text{K}^{-1}$ in Si), which destroys open-loop unitary fidelity across cascaded MZI stages, and (2) **exponential Walden-FoM ADC conversion energy** ($E_{\text{ADC}} \propto 2^{b_a}$), which easily pushes mixed-signal inference above digital FP8/FP16 energy if converter bit-widths are over-provisioned.

This lab designs, proves in pure **Lean 4.36.0 core**, and simulates two novel algorithms while falsifying three concrete dead-end baselines.

## Novel Algorithms

1. **`ThermoTrack-MZI` (`simulator.py`)**:
   - Injects orthogonal DFT pilot probes (`0.80%` duty cycle) and solves a damped Gauss-Newton inverse problem directly on the Clements $N \times N$ MZI phase shifters $(\theta_k, \phi_k)$, mapping updates through the inverse thermal crosstalk matrix $C_{\text{xtalk}}^{-1}$ to cancel both direct thermal drift and nearest-neighbor crosstalk.
   - Recovers Clements $N=8$ (`28` MZIs, exact ideal FP64 parity `4.996e-16`) relative error from **`65.71%` $\to$ `0.19%`** at $\Delta T = 3\text{ K}$ (**`+50.72 dB` SQNR**, **`118,015×` MSE reduction**) and from **`101.03%` $\to$ `0.18%`** at $\Delta T = 5\text{ K}$ (**`+54.93 dB`**, **`311,387×` MSE reduction**).
2. **`BitBudget-CoOpt` (`simulator.py`)**:
   - Solves the exact discrete Pareto co-optimization over array size $N$ and asymmetric converter bit-widths $(b_{\text{DAC}}, b_{\text{ADC}})$ matched to the intrinsic analog noise floor (`ENOB = 7.0`).
   - Discovers the asymmetric optimum **`(b_dac = 8, b_adc = 6)`** (spending 2 extra cheap DAC bits to save 1 expensive Walden-FoM ADC bit), achieving **`0.0770 pJ/MAC`** (`77.0 fJ/MAC`) at $N=64$ and **`0.0485 pJ/MAC`** (`48.5 fJ/MAC`) at $N=128$ at **`30.17 dB` SQNR** — **`4.55×`** lower energy than digital 4nm FP8 (`0.35 pJ/MAC`), **`14.29×`** lower than digital FP16 (`1.10 pJ/MAC`), and **`21.45×–83.79×`** lower than over-provisioned 12–14 bit ADCs.

## Headline Quantitative Results

| Configuration | Array $N$ | $(b_{\text{DAC}}, b_{\text{ADC}})$ | Energy (`pJ/MAC`) | End-to-End SQNR | vs `BitBudget-CoOpt` ($N=64$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`BitBudget-CoOpt` (Optimal $N=64$)** | `64` | `(8, 6)` | **`0.0770 pJ/MAC`** | **`30.17 dB`** | `1.00×` (**`4.55×` vs FP8**) |
| **`BitBudget-CoOpt` (Optimal $N=128$)** | `128` | `(8, 6)` | **`0.0485 pJ/MAC`** | **`30.17 dB`** | `0.63×` (**`7.22×` vs FP8**) |
| **Dead End F2: 12-bit ADC** | `64` | `(8, 12)` | `1.6520 pJ/MAC` | `36.40 dB` | **`21.45×` worse** (`+6.23 dB`) |
| **Dead End F2: 14-bit ADC** | `64` | `(8, 14)` | `6.4520 pJ/MAC` | `36.40 dB` | **`83.79×` worse** (`+0.00 dB` vs 12b) |
| **Dead End F3: Naive 4-bit Small Array** | `8` | `(4, 4)` | `0.0860 pJ/MAC` | `16.27 dB` | **`1.12×` worse & FAILS `30 dB`** |

## Formal Proofs
- `PROOFS.md`: Complete analytical derivations for all 10 theorems.
- `proofs.lean`: Machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms).

## Reproduction Commands
```bash
/usr/bin/lean analog-photonic-mzi-noise-calib/proofs.lean
python3 analog-photonic-mzi-noise-calib/simulator.py
python3 analog-photonic-mzi-noise-calib/verify.py
pytest -q analog-photonic-mzi-noise-calib/tests
```
