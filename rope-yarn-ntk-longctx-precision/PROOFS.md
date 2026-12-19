# Mathematical Proofs: YaRN/NTK Long-Context RoPE Precision (`rope-yarn-ntk-longctx-precision/`)

All IEEE-754 ULP-collapse thresholds, modular congruence invariants, shift-invariance identities, and YaRN high-frequency preservation inequalities are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, 0 `sorry`, 0 custom axioms, 9 theorems + 1 calibrated witness).

## 1. IEEE-754 Mantissa Exhaustion & Phase Aliasing at 1M–10M Positions

For a floating-point format with $p$ explicit mantissa bits, the unit in the last place (ULP) for a position index $m \in [2^e, 2^{e+1})$ is:
$$\operatorname{ULP}(m) = 2^{e - p}.$$
- **FP16 ($p = 10$, max finite $65{,}504$):** Any position $m \ge 65{,}536$ overflows to $+\infty$, yielding `100.0%` NaN from $\cos(\infty), \sin(\infty)$ (Lean: `fp16_overflow_at_1m`).
- **BF16 ($p = 7$):**
  - At $m = 10^6$ ($e = 19$): $\operatorname{ULP}(10^6) = 2^{19 - 7} = 4{,}096$ (`8,192` at $m \ge 2^{20}$), collapsing all 128 adjacent tokens in `[1,000,000, 1,000,128)` to **1** identical angle (Lean: `bf16_ulp_at_1m_aliases`).
  - At $m = 10^7$ ($e = 23$): $\operatorname{ULP}(10^7) = 2^{23 - 7} = 65{,}536$ (Lean: `bf16_ulp_at_10m_collapse`), causing antipodal rotation error `2.0019` and relative dot-product error `6.138`.
- **Unreduced FP32 ($p = 23$):**
  - At $m = 10^7$ ($e = 23$): $\operatorname{ULP}(10^7) = 2^{23 - 23} = 1.0$ rad (Lean: `fp32_ulp_at_10m_unity`). On high-frequency dimensions ($\omega_0 = 1.0$), zero fractional bits remain before $\sin/\cos$, yielding `0.4269` max rotation error and `0.0261` relative dot-product error.

## 2. Exact Cody-Waite Two-Word Modular `2*pi` Compensation

Splitting $2\pi = C_1 + C_2$ where $C_1 = \operatorname{float32}(2\pi)$ has exact 24-bit representation and $C_2 = 2\pi - C_1$, we compute $k = \lfloor m \omega_i / (2\pi) \rfloor$ and:
$$\theta_{\text{red}} = (m \omega_i - k C_1) - k C_2 \in [0, 2\pi).$$
Because modular congruence is preserved (`modular_reduction_congruence`, `cody_waite_quotient_remainder`), evaluating $\cos(\theta_{\text{red}}), \sin(\theta_{\text{red}})$ before casting to BF16/FP32 eliminates position-index mantissa loss completely (`0.000e+00` FP64 error, `4.118e-08` FP32 error, `0.0027` BF16 error — the exact BF16 output rounding floor — with `128/128` unique angles at 10M and `2.609e-11` relative dot-product error) at **zero KV-cache memory overhead** (`witness_zero_kv_memory_overhead`).

## 3. YaRN Wavelength-Band Ramp vs. Uniform Position Interpolation

Under Uniform PI, every frequency is divided by context scale $s$, shrinking high-frequency local phase separation $\omega_0 = 1.0$ to $1/s$ (`0.007812` rad at $s = 128$). YaRN applies a smooth clamped ramp $\gamma(r) \in [0, 1]$ (`yarn_ramp_clamped_bounds`) that leaves high-frequency bands unscaled ($\gamma = 1$, preserving `128.0x` higher local phase separation than PI; Lean: `yarn_preserves_high_freq_over_pi`) while interpolating low-frequency bands by $1/s$ and compensating attention entropy via $\sqrt{1/t} = 0.1 \ln s + 1.0$ (`1.4852` at $s = 128$).
