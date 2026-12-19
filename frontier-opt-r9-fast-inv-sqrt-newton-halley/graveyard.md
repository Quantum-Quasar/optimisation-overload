# Graveyard: Rejected & Failed Designs

Quantitative record of naive inverse-square-root approximations that diverge, drift, or fail on IEEE-754 edge cases.

## 1. Naive Taylor / Binomial Expansion Around $x = 1$ (`[NOT PROMISING]`)
- **Idea:** Approximate $x^{-1/2} = \sum_{k=0}^n \binom{-1/2}{k} (x - 1)^k = 1 - \frac{1}{2}(x-1) + \frac{3}{8}(x-1)^2 - \dots$ directly without exponent range reduction.
- **Failure Mode:** The binomial series for $(1 + \delta)^{-1/2}$ has radius of convergence strictly $|\delta| < 1$, i.e. $x \in (0, 2)$. For any RMSNorm variance $x \ge 2$ (common when transformer residual-stream activations grow to $\sigma \ge 1.5$), the Taylor series **diverges exponentially** (`|err| > 100%` at $x = 3$, `> 10^6` at $x = 10$). IEEE-754 bit-reinterpretation `C - (i >> 1)` solves range reduction across all 60+ FP32 decades (`[1e-30, 1e30]`) in 2 integer instructions.

## 2. Uncalibrated Magic Constant (`C_base = 0x5f400000` with $\sigma = 0$) (`[NOT PROMISING]`)
- **Idea:** Use the unshifted exponent-only base constant `3 * 127 * 2^22 = 0x5f400000` without Lomont's mantissa shift $\sigma \approx 0.0430357$.
- **Failure Mode:** Because $\log_2(1 + m) \ge m$ on $m \in [0, 1)$, setting $\sigma = 0$ leaves a one-sided bias of up to `8.6%` (`0.086`) on the raw seed instead of Lomont's balanced `3.44%` (`0.03437`), inflating 1-step Newton max error from `0.175%` (`1.751e-03`) to `> 1.1%` (`> 6×` worse) and pushing 1-step Halley error up by `> 15×`.

## 3. IEEE-754 Subnormal Numbers (`x < 1.175e-38` in FP32) (`[EDGE CASE / GUARD REQUIRED]`)
- **Idea:** Apply `C - (i >> 1)` directly to subnormal inputs where the biased exponent field is `E_biased = 0`.
- **Failure Mode:** For subnormal floats, the implicit leading `1.` bit disappears and the exponent is fixed at `-126` rather than `E_biased - 127`, breaking the piecewise-linear $\log_2(1 + m) \approx m + \sigma$ encoding (yielding $> 50\%$ seed error or overflow on `x < 1e-40`). In Transformer RMSNorm, the mandatory `eps = 1e-6` floor (`ms = mean(x^2) + eps >= 1e-6 >> 1.175e-38`) mathematically guarantees every input to `fast_inv_sqrt` is strictly a normal positive float.

## 4. Rational Halley Step `y * (3 + u) / (1 + 3*u)` (`[NOT PROMISING]` for Zero-Division Target)
- **Idea:** Use the classic Padé `[1/1]` rational Halley iteration instead of the division-free polynomial `y * (15/8 - 10/8 * u + 3/8 * u^2)`.
- **Failure Mode:** Re-introduces a hardware floating-point division instruction (`div`, ~14–20 cycles non-pipelined) on every step, defeating the primary goal of eliminating SFU `sqrt + div` bottlenecks in RMSNorm. The polynomial form achieves the exact same $O(e^3)$ cubic convergence order using only pipelined FMAs (`0` divisions).
