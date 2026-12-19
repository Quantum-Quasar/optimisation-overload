# Falsification Graveyard — Rejected Naive Designs

All dead ends below were quantitatively verified in `sim.py` (`seed=42`, FP64 parity target `< 1e-12`).

## 1. `[NOT PROMISING]` Blind Scalar Postponement When `d_out > d_in` (FFN Up-Proj / LM Head)
- **Design**: Apply `y = (X @ W_fused^T) * inv_rms` unconditionally to every linear projection, including expanding layers (`d_out > d_in`).
- **Failure Mode**: Moving scalar multiplication across an expanding projection applies `inv_rms` to `d_out` outputs instead of `d_in` inputs, multiplying scaling FLOPs by `d_out / d_in` (proved formally in Lean 4 Theorem 11: `postponed_scaling_crossover_penalty`).
- **Measured Impact (`T = 4096`)**:
  - FFN Up-Projection (`8192 -> 28672`): **`-75.00%` net FLOP savings** (`117.4M` vs `67.1M` ops; `3.50×` more scaling muls).
  - LM Head (`8192 -> 128256`): **`-682.81%` net FLOP savings** (`525.3M` vs `67.1M` ops; `15.66×` more scaling muls).
- **`breaks_at`**: `d_out > d_in` (unless `inv_rms` is folded into a quantized GEMM epilogue scale at zero extra op cost).

## 2. `[NOT PROMISING]` Folded `W_centered @ X` Under Extreme DC-Offset Activations (`|μ| >> σ`)
- **Design**: Use `W_centered = W_g - mean_row(W_g)` directly on raw `X` when activations carry a massive common-mode DC bias (`μ = 1e10, σ = 1.0`).
- **Failure Mode**: Although `W_centered @ X = W_g @ (X - μ 1)` is algebraically exact (Lean 4 Theorem 7), floating-point evaluation of `W_centered @ X` adds and cancels `O(10^{10})` partial products, wiping out ~10 decimal digits of mantissa precision.
- **Measured Impact**: Relative Frobenius error degrades to **`5.382e-06`** (`max_abs_err = 3.914e-05`), violating `< 1e-12` by over `6` orders of magnitude.
- **`breaks_at`**: `|μ| / σ > 10^4` in FP64 (and `|μ| / σ > 10^2` in FP16/BF16); requires pre-centering `X - μ` when extreme common-mode offsets exist.

## 3. `[NOT PROMISING]` Naive Single-Pass `E[x^2] - E[x]^2` Variance Estimator
- **Design**: Avoid reading `X` twice for LayerNorm statistics by computing `Var(x) = mean(x^2) - mean(x)^2` in one pass.
- **Failure Mode**: Catastrophic cancellation between `E[x^2] ≈ μ^2` and `E[x]^2 ≈ μ^2` destroys all significant bits of variance (and frequently produces negative variance clamped to `0`, exploding `1 / sqrt(var + eps)`).
- **Measured Impact (`μ = 1e8, σ = 1.0`)**: Relative Frobenius error explodes to **`6.915e+02`** (`max_abs_err = 5.189e+03`, complete numerical corruption).
- **`breaks_at`**: `|μ| / σ > 10^7` in FP64 (`> 10^3` in FP32, `> 10^1` in FP16); use shifted-mean or Welford's online variance.

## 4. `[NOT PROMISING]` Illegal Absorption Across Nonlinear Activations (`SiLU(RMSNorm(x))`)
- **Design**: Fold RMSNorm gain `γ` into a downstream weight matrix `W` across an intervening elementwise nonlinearity (`SiLU(γ ⊙ x) -> γ ⊙ SiLU(x)`).
- **Failure Mode**: Nonlinear activations do not commute with diagonal scaling (`SiLU(γ_j x_j) ≠ γ_j SiLU(x_j)`).
- **Measured Impact**: Relative Frobenius error jumps to **`1.107e-01`** (`max_abs_err = 4.345e-01`, `11.1%` output corruption).
- **`breaks_at`**: Any non-homogeneous activation (`SiLU`, `GELU`, `tanh`, `sigmoid`) or non-linearized residual merge between the Norm and Linear layers.
