# Optimization Graveyard: Polynomial Evaluation (Naive, Horner, Estrin)

Dead-end and `[NOT PROMISING]` regimes documented with exact failure mechanisms and `breaks_at` thresholds.

## 1. `[NOT PROMISING]` Naive Power-by-Power Monomial Evaluation ($\sum_{k=0}^n c_k x^k$)
- **Mechanism:** Recomputing $x^k$ from scratch for each term executes $\sum_{k=1}^n k = n(n+1)/2$ multiplications instead of Horner's optimal $n$ multiplications (Ostrowski/Pan lower bound), inflating both ALU traffic and rounding error.
- **`breaks_at`:** Every degree $n \ge 2$ (`horner_mults_strictly_less_naive`); at $n = 64$, naive evaluation wastes `2,080` multiplications vs `64` (**32.50×** excess work, `344.7 ms` vs `8.56 ms` on 100k FP64 points).

## 2. `[NOT PROMISING]` Serial Horner's Rule on Latency-Bound Superscalar / GPU Warp Pipelines
- **Mechanism:** Although Horner minimizes total multiplications ($n$), every FMA `acc = acc * x + c_k` depends directly on the immediately preceding FMA's output. On a modern 4-cycle FMA pipeline (x86 AVX-512, Apple M-series, NVIDIA Hopper/Blackwell), a 2-wide or 4-wide FMA unit sits 75%–87.5% idle waiting on the serial `4n`-cycle dependency chain.
- **`breaks_at`:** Degree $n \ge 8$ on a 2-wide, 4-cycle FMA pipeline when evaluating a single stream or register-bound scalar/transcendental approximation:
  - `n = 16`: Horner stalls for `64` cycles vs Estrin's `27` cycles (**2.37×** stall penalty).
  - `n = 32`: Horner stalls for `128` cycles vs Estrin's `39` cycles (**3.28×** stall penalty).
  - `n = 64`: Horner stalls for `256` cycles vs Estrin's `59` cycles (**4.34×** stall penalty).

## 3. `[NOT PROMISING]` High-Degree Monomial / Estrin Evaluation at Large $|x| \gg 1$
- **Mechanism:** Estrin's pairwise tree explicitly computes repeated squares $x^2, x^4, x^8, \dots, x^{2^{\lceil \log_2 n \rceil}}$; if $|x| \gg 1$ and $n$ is large, intermediate powers $x^{2^k}$ overflow IEEE-754 FP64 (`> 1.797e308`) or lose significant precision before recombining with tiny high-order coefficients $c_k$, even when the final polynomial value is modest.
- **`breaks_at`:** $|x|^n > 10^{308}$ (e.g., $|x| = 10^5, n = 64 \Rightarrow x^{64} = 10^{320} = \text{Inf}$ in FP64) or ill-conditioned Wilkinson-like polynomials where $|c_k x^k| \gg |P(x)|$; requires range reduction (e.g., Cody-Waite / argument reduction into $[-1, 1]$) or Chebyshev/Clenshaw basis before Estrin/Horner evaluation.
