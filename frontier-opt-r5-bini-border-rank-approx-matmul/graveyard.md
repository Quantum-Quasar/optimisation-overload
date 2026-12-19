# Falsification Graveyard — `frontier-opt-r5-bini-border-rank-approx-matmul`

Documented failed/naive designs with exact quantitative failure modes.

## 1. Pushing $\varepsilon \to 10^{-14}$ in FP64 ("Make $\varepsilon$ Tiny to Get Exactness")
- **Failure Mode:** Bini's border-rank algorithm divides linear combinations of $O(1)$ products by $\varepsilon$ (`1 / eps`). At depth $k$, roundoff error scales as $O(\epsilon_{\text{mach}} / \varepsilon^k)$ while truncation error scales as $O(\varepsilon)$.
- **Quantitative Impact:** Verified in `sim.py`: at $\varepsilon = 10^{-14}$ in FP64, single-level `2×2×3` relative error **explodes to `5.11e-3`** (worse than $\varepsilon = 10^{-3}$!). At depth 3 (`12×12×12`), even $\varepsilon = 10^{-4}$ hits the `eps_mach / eps^3 ≈ 2e-4` roundoff wall where Richardson-2pt degrades from `3.26e-6` (`eps = 1e-3`) back up to `2.28e-3`.
- **Salvage:** Choose $\varepsilon \approx 10^{-2}$ to $10^{-3}$ paired with Richardson or antithetic extrapolation (`2.30e-14` / `6.68e-15` on `2×2×3`; `1.28e-6` on `12×12×12`), or convert symbolically via polynomial interpolation over $3k+1$ evaluation points (Bini's exact conversion theorem).

## 2. Running Bini-10 Directly in FP32 at $\varepsilon = 10^{-6}$
- **Failure Mode:** FP32 machine epsilon is `1.19e-7`; dividing by $\varepsilon = 10^{-6}$ leaves fewer than 4 bits of mantissa precision.
- **Quantitative Impact:** Verified in `sim.py`: relative Frobenius error reaches **`7.62e-2`** (`7.6%` error) — completely unusable for numerical linear algebra.
- **Salvage:** Accumulate border-rank `1/ε` differences in FP64 (or use $\varepsilon \ge 10^{-2}$ with antithetic cancellation).

## 3. Naive Single-Depth Richardson Extrapolation for Practical FLOP Savings
- **Failure Mode:** 2-point Richardson extrapolation evaluates Bini-10 **twice** (`2 × 10 = 20` mults > `12` naive mults) to cancel $O(\varepsilon)$ at depth 1.
- **Quantitative Impact:** At depth `k = 1`, exact interpolation costs `20` mults vs `12` naive (a `1.67×` regression!). Only at high recursive tensor power $N$ (`12^N × 12^N`), where the degree of the error polynomial grows linearly `O(N)` while multiplications grow exponentially `1000^N` vs `1728^N`, does exact conversion amortize to `(3N+1) · 1000^N = O(n^{2.77989 + o(1)})`.
- **Salvage:** Border rank is an **asymptotic / high-depth** algebraic lever (or exact-conversion via Bini's theorem at large $N$), not a drop-in depth-1 replacement for `2×2×3` BLAS microkernels.
