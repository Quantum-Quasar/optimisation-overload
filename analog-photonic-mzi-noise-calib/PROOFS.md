# Formal Proofs: `analog-photonic-mzi-noise-calib`

All 10 theorems below are **machine-checked in pure Lean 4.36.0 core** (`analog-photonic-mzi-noise-calib/proofs.lean`, `Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms).

---

## Theorem 1 — Exact Clements Mesh MZI & Phase-Shifter Count (`clements_mzi_count_exact`)

**Claim.** For any $N \in \mathbb{N}$, $N(N-1)$ is even, so an $N \times N$ Clements photonic unitary mesh contains exactly $M(N) = N(N-1)/2$ Mach-Zehnder Interferometers and $2 M(N) = N(N-1)$ thermo-optic phase shifters $(\theta_k, \phi_k)$.

---

## Theorem 2 — Walden-FoM ADC Exponential Doubling (`adc_energy_exponential_doubling`)

**Claim.** Under the Walden Figure-of-Merit model $E_{\text{ADC}}(b) = E_0 \cdot 2^b$, incrementing ADC resolution by 1 bit strictly doubles conversion energy: $E_{\text{ADC}}(b+1) = 2 \cdot E_{\text{ADC}}(b)$.

---

## Theorem 3 — Dead End F2 Certificate: ADC Over-Provisioning Penalty (`adc_overprovisioning_penalty`)

**Claim.** Over-provisioning an ADC by $\Delta b$ bits above the noise-floor-matched optimum $b$ multiplies ADC energy by $2^{\Delta b}$: $E_{\text{ADC}}(b + \Delta b) = 2^{\Delta b} \cdot E_{\text{ADC}}(b)$ (e.g., $\Delta b = 6$ bits from 6-bit to 12-bit causes a $64\times$ ADC energy blowup).

---

## Theorem 4 — Array-Size Peripheral Amortization Monotonicity (`array_amortization_strict_monotone`)

**Claim.** For fixed peripheral energy $E_{\text{periph}} = E_{\text{DAC}} + E_{\text{ADC}} > 0$ and array sizes $0 < N_1 < N_2$, amortized peripheral energy per MAC strictly decreases: $E_{\text{periph}} / N_2 < E_{\text{periph}} / N_1$ (proved exact via cross-multiplication $E_{\text{periph}} \cdot N_1 < E_{\text{periph}} \cdot N_2$).

---

## Theorem 5 — Analog Noise Floor Lower Bound (`total_mse_bounded_below_by_analog_floor`)

**Claim.** End-to-end inference MSE satisfies $\sigma_{\text{total}}^2 = \sigma_{\text{analog}}^2 + \sigma_{\text{DAC}}^2 + \sigma_{\text{ADC}}^2 \ge \sigma_{\text{analog}}^2$: increasing digital converter bit-width can never reduce total error below the intrinsic photonic/analog noise floor.

---

## Theorem 6 — Noise-Floor-Matched Diminishing Returns (`noise_floor_matched_diminishing_returns`)

**Claim.** Whenever ADC quantization MSE already satisfies $\sigma_{\text{ADC}}^2 \le \sigma_{\text{analog}}^2 + \sigma_{\text{DAC}}^2$, even an infinite-resolution ideal ADC ($\sigma_{\text{ADC}}'^2 = 0$) reduces total MSE by at most a factor of $2$ ($\le 3\text{ dB}$ SQNR), whereas finite over-provisioning incurs exponential $2^{\Delta b}$ energy growth.

---

## Theorem 7 — Dead End F1 Certificate: Linear Depth Accumulation of Thermal Drift (`thermal_drift_linear_depth_accumulation`)

**Claim.** Worst-case cumulative phase error across $D$ cascaded MZI stages scales linearly as $D \cdot \delta_{\max}$, strictly doubling whenever mesh depth $D > 0$ doubles.

---

## Theorem 8 — Closed-Loop Pilot Calibration Quadratic MSE Suppression (`pilot_calibration_quadratic_mse_suppression`)

**Claim.** If closed-loop `ThermoTrack-MZI` pilot calibration attenuates residual RMS phase error by factor $k$ ($k \cdot \epsilon_{\text{cal}} \le \epsilon_{\text{open}}$), then residual MSE drops by at least $k^2$: $k^2 \epsilon_{\text{cal}}^2 \le \epsilon_{\text{open}}^2$.

---

## Theorem 9 — Exact Sub-pJ/MAC Feasibility Criterion (`sub_pj_mac_feasibility_criterion`)

**Claim.** Total energy per MAC $(E_{\text{opt}} \cdot N + E_{\text{DAC}} + E_{\text{ADC}}) / N$ is strictly below $1000\text{ fJ/MAC}$ ($1.0\text{ pJ/MAC}$) whenever $E_{\text{opt}} \cdot N + E_{\text{DAC}} + E_{\text{ADC}} < 1000 \cdot N$.

---

## Theorem 10 — Concrete `BitBudget-CoOpt` vs 12-bit Over-Provisioned Witness (`concrete_bitbudget_sub_pj_vs_12bit_witness`)

**Claim.** With $N = 64$, $E_{\text{opt}} = 20\text{ fJ/MAC}$, $E_{\text{DAC}}(6) = 512\text{ fJ}$, and Walden FoM $25\text{ fJ/step}$, a 7-bit ADC achieves $78\text{ fJ/MAC}$ ($0.078\text{ pJ/MAC} < 1.0\text{ pJ/MAC}$), strictly beating a 12-bit ADC ($1628\text{ fJ/MAC} = 1.628\text{ pJ/MAC}$) by $>20\times$.
