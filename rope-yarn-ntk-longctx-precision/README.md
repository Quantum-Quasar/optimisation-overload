# YaRN/NTK Long-Context RoPE Precision & Phase-Aliasing (`rope-yarn-ntk-longctx-precision/`)

Numerical stability and FP16/BF16/FP32 phase-aliasing analysis of YaRN/NTK-scaled Rotary Position Embeddings (RoPE) at 1M–10M token positions, with exact Cody-Waite mixed-precision trigonometric compensation.

## Pathways Tested
1. **`Mod2Pi-Compensated-RoPE` (`[PROMISING]`)**: Cody-Waite two-word / FP64 modular $2\pi$ range reduction before `sin`/`cos`, casting only the final `(cos, sin)` to FP32/BF16 (zero KV-cache memory overhead).
2. **`YaRN-Ramp-MixedPrec-RoPE` (`[PROMISING]`)**: YaRN smooth wavelength-band ramp $\gamma(r)$ + attention temperature compensation ($\sqrt{1/t} = 0.1 \ln s + 1.0$) fused with `Mod2Pi-Compensated-RoPE`.
3. **`Naive-BF16-FP16-RoPE` (`[NOT PROMISING]`)**: Direct BF16/FP16 `m * omega_i` evaluation (100% FP16 NaN at $\ge 65{,}536$; 100% BF16 position aliasing at 1M–10M).
4. **`Naive-FP32-Unreduced-RoPE` (`[NOT PROMISING]`)**: Unreduced FP32 `sin/cos(float32(m) * float32(omega_i))` (`0.4269` max rotation error at 10M).
5. **`Uniform-PI-NoRamp-RoPE` (`[NOT PROMISING]`)**: Uniform linear Position Interpolation dividing all frequencies by $s$ (collapses high-frequency local angular resolution by `128.0x` at $s = 128$).

## Headline Quantitative Results (Scale $s = 128$, $d_h = 128$, Seed 42)
- **At 1M tokens (`[1,000,000..1,000,127]`):**
  - `Mod2Pi-Compensated-RoPE`: `0.000e+00` (FP64), `4.144e-08` (FP32), `0.0027` (BF16 output), **`128/128`** unique BF16 angles.
  - `Naive-FP16`: **`100.0%` NaN/Inf**; `Naive-BF16`: `2.0016` rot err (**`1/128`** unique angles); `Naive-FP32`: `0.0485` rot err.
- **At 10M tokens (`[10,000,000..10,000,127]`):**
  - `Mod2Pi-Compensated-RoPE`: `0.000e+00` (FP64), `4.118e-08` (FP32), `0.0027` (BF16 output), `rel_dot_err = 2.609e-11`, **`128/128`** unique BF16 angles.
  - `Naive-FP16`: **`100.0%` NaN/Inf**; `Naive-BF16`: `2.0019` rot err (**`1/128`** unique angles); `Naive-FP32`: `0.4269` rot err (`rel_dot_err = 0.0261`, `10^9x` worse than CW-FP64).
- **High-Frequency Local Separation ($s = 128$):** `YaRN-Ramp-MixedPrec-RoPE` preserves `1.0000 rad/tok` vs `0.007812 rad/tok` for `Uniform-PI` (**`128.0x`** preserved), with entropy temperature scale `mscale = 1.4852`.

## Reproduction
```bash
/usr/bin/lean rope-yarn-ntk-longctx-precision/proofs.lean
python3 rope-yarn-ntk-longctx-precision/verify.py
pytest -q rope-yarn-ntk-longctx-precision/
```
