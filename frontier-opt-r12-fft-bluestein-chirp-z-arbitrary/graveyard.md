# Graveyard: `[NOT PROMISING]` Regimes & Failure Modes

This graveyard documents the algorithmic bottlenecks, aliasing traps, and sign bugs eliminated by Bluestein's Chirp-Z Transform.

---

## 1. `[NOT PROMISING]` Naive `O(N^2)` DFT Fallback on Large Prime Lengths
- **Mechanism:** When a sequence length $N$ is prime (e.g., $N = 1009, 2003, 4099$), Cooley–Tukey radix factorization cannot split $N$, causing naive FFT implementations to fall back to direct $\mathcal{O}(N^2)$ matrix-vector multiplication (`8 * N^2` real FLOPs).
- **Why it breaks (`breaks_at`):** Quadratic growth explodes both compute and memory (`W` matrix alone takes `16 * N^2` bytes). At $N = 2003$, naive DFT costs `32,096,072` FLOPs (`320.44 ms`) vs Bluestein's `785,916` FLOPs (`1.99 ms`) — a **`40.84x` FLOP penalty** and **`160.8x` wall-clock slowdown** (Lean 4 Theorems 7–8).

## 2. `[NOT PROMISING]` Under-Padded Circular Convolution (`M < 2*N - 1`)
- **Mechanism:** Padding the chirp sequences $a, b$ only to the next power of 2 $\ge N$ (e.g., $M = 1024$ for $N = 1009$) instead of $M \ge 2N - 1$ ($M = 2048$).
- **Why it breaks (`breaks_at`):** Bluestein's convolution requires all lags $k - n \in \{-(N-1), \dots, +(N-1)\}$ (`2N - 1` distinct lags). Whenever $M < 2N - 1$, positive lags $d_1 \in [0, N)$ collide modulo $M$ with negative lags $M - d_2$, corrupting output bins with $\mathcal{O}(1)$ circular wrap-around aliasing.
- **Fix (Lean 4 Theorems 3, 4, 6):** Enforcing $M = 2^{\lceil \log_2(2N-1) \rceil}$ guarantees $2N - 1 \le M < 4N$: zero wrap-around collision with at most $4\times$ padding overhead.

## 3. `[NOT PROMISING]` Chirp Sign-Error Bug (`W^{+k^2/2}` vs `W^{-k^2/2}`) & Unreduced `n^2` Phase
- **Mechanism:** Flipping the sign of the chirp exponent in `a[n] = x[n] * W^{+n^2/2}` vs `b[m] = W^{-m^2/2}` (or forgetting to conjugate `b` relative to `a`), or computing `exp(-i * pi * n^2 / N)` without reducing `n^2 mod (2*N)`.
- **Why it breaks (`breaks_at`):**
  - **Sign flip:** From `2*n*k = n^2 + k^2 - (k - n)^2` (Lean 4 Theorems 1–2), `exp(-i*pi*2*n*k/N) = exp(-i*pi*n^2/N) * exp(-i*pi*k^2/N) * exp(+i*pi*(k-n)^2/N)`. Using the same sign on `b` as on `a` computes `n^2 + k^2 + (k - n)^2` instead of `2*n*k`, producing complete garbage.
  - **Unreduced `n^2`:** For large $N$, $n^2$ reaches $10^7$–$10^{12}$, losing floating-point precision inside `sin/cos` argument reduction. Reducing `(n * n) % (2 * N)` in exact `int64` preserves `< 2e-13` agreement with `np.fft.fft` even at $N = 2003$.
