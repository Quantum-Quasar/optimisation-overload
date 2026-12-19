# Ledger: YaRN/NTK Long-Context RoPE Numerical Stability & Phase-Aliasing (1M–10M)
- **Directory:** `rope-yarn-ntk-longctx-precision/`
- **Audit Section(s):** `Sec 4.4 / Sec 3.5`
- **Verification Contract:** `python3 rope-yarn-ntk-longctx-precision/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Mod2Pi-Compensated-RoPE` | `[PROMISING]` | At 10M: `0.000e+00` FP64 err, `4.118e-08` FP32 err, `0.0027` BF16 err, `128/128` unique BF16 angles, `2.609e-11` rel-dot err, `0` KV memory overhead | Yes (exact mod $2\pi$ before cast) | Cody-Waite two-word modular reduction eliminates mantissa exhaustion before trig evaluation |
| `YaRN-Ramp-MixedPrec-RoPE` | `[PROMISING]` | Preserves `128.0x` higher high-freq local step vs Uniform-PI (`1.0000` vs `0.007812` rad/tok at $s=128$), `mscale = 1.4852` | Yes (exact ramp + mod $2\pi$) | Smooth wavelength ramp keeps local dims unscaled while interpolating global dims |
| `Naive-BF16-FP16-RoPE` | `[NOT PROMISING]` | FP16: `100.0%` NaN at $\ge 65{,}536$; BF16: `1/128` unique angles & `2.0019` rot err at 10M | No (overflow / collapse) | FP16 overflows at 65,504; BF16 ULP = `4096` at 1M and `65536` at 10M |
| `Naive-FP32-Unreduced-RoPE` | `[NOT PROMISING]` | At 10M: `0.4269` max rot err (`1.04e7x` worse than CW-FP32), `0.0261` rel-dot err | No | FP32 23-bit mantissa has ULP = `1.0` rad at $m \ge 2^{23} = 8.39\text{M}$ |
| `Uniform-PI-NoRamp-RoPE` | `[NOT PROMISING]` | Shrinks high-freq local step `128.0x` (`1.0000 -> 0.007812` rad/tok) at $s=128$ | No (distorts local band) | Uniform scaling destroys high-frequency local positional distinguishability |

## Reusable Verified Primitives (For Other Problems)
- **Cody-Waite Two-Word Modular `2*pi` RoPE Reducer (`mod2pi_compensated_rope` in `simulator.py`, Lean: `modular_reduction_congruence`, `cody_waite_quotient_remainder`)**: Drop-in mixed-precision rotary embedding kernel that eliminates 1M–10M phase aliasing while keeping BF16/FP16 KV cache footprint unchanged.
- **IEEE-754 Position-ULP Collapse Bounds (Lean: `fp16_overflow_at_1m`, `bf16_ulp_at_1m_aliases`, `bf16_ulp_at_10m_collapse`, `fp32_ulp_at_10m_unity`)**: Exact machine-checked thresholds for when FP16, BF16, and unreduced FP32 RoPE break.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Naive-BF16-FP16-RoPE` — Computing `m * omega_i` directly in FP16 or BF16.
  - **`breaks_at`:** FP16 fails with `100.0%` NaN at `m = 65,536` (`> 65,504`); BF16 begins aliasing adjacent integers at `m = 256` (`ULP = 2`) and collapses `4,096` tokens/angle at 1M (`65,536` tokens/angle at 10M, `rot_err = 2.0019`).
  - **`salvage`:** Final `(cos, sin)` values can still be stored/applied in BF16 (`0.0027` error, `128/128` unique angles) *after* high-precision modular reduction.
  - **`closeness`:** Safe only for short contexts ($m < 128$ in BF16, $m < 2{,}048$ in FP16).
- **`kind`:** `counterexample`
  - **`strategy`:** `Naive-FP32-Unreduced-RoPE` — Direct `sin/cos(float32(m) * float32(omega_i))` without modular `2*pi` reduction.
  - **`breaks_at`:** Exceeds `0.0485` rad error at 1M and reaches `0.4269` rot error (`ULP = 1.0` rad) at `m = 10M` (`> 2^23 = 8,388,608`).
  - **`salvage`:** Standard FP32 `sinf`/`cosf` instructions remain fully accurate (`4.118e-08` error) once preceded by Cody-Waite modular reduction.
  - **`closeness`:** Acceptable only for contexts $m \le 131{,}072$ where FP32 ULP $\le 0.0156$ rad.
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Uniform-PI-NoRamp-RoPE` — Dividing all RoPE frequencies uniformly by context scale $s$.
  - **`breaks_at`:** Large context scales ($s \ge 32$–$128$), compressing high-frequency local angular step by `128.0x` (`0.007812` rad/tok).
  - **`salvage`:** Low-frequency scaling $\omega_i / s$ is reused inside YaRN for the $\gamma = 0$ global band.
  - **`closeness`:** Viable only for small extension factors ($s \le 4$) with full fine-tuning.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend Cody-Waite reduction to double-FP32 (two `float32` FMA registers) for pure-FP32 GPU hardware without FP64 units at 100M+ tokens.
- [ ] Compose with MLA-v2 decoupled RoPE head (`d_r = 64`) at 10M context.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.4 / 3.5:** `[Empirical Note — Promising]` Cody-Waite two-word modular $2\pi$ range reduction fused with YaRN wavelength-band ramping (`rope-yarn-ntk-longctx-precision/`) eliminates 1M–10M RoPE phase aliasing (`0.000e+00` FP64, `4.118e-08` FP32, `0.0027` BF16, `128/128` unique angles at 10M) at zero KV memory overhead while preserving `128.0x` local resolution over Uniform-PI.
- **Section 4.4:** `[Empirical Note — Not Promising / Falsified]` Direct FP16 (`100%` NaN $\ge 65{,}536$), direct BF16 (`1/128` unique angles at 1M–10M), unreduced FP32 (`0.4269` rot err at 10M), and Uniform-PI (`128x` local collapse) are falsified.
