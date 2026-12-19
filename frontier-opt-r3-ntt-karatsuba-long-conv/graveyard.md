# Falsification Graveyard: Rejected Naive Long-Convolution Designs (`NTT + Overlap-Save`)

All experiments below are evaluated on deterministic causal convolution streams across $N \in [64, 16384]$ over $\mathbb{Z}_p$ ($p = 998244353 = 119 \cdot 2^{23} + 1$, $g = 3$) and float64 Hyena-style long-convolution sequences.

---

## 1. `[NOT PROMISING]` Naive $O(N^2)$ Direct Causal Convolution

- **Design:** Evaluate $y[t] = \sum_{j=0}^{t} h[j] x[t - j]$ directly via nested/tap-wise accumulation.
- **Failure Mode:** Quadratic $O(N^2)$ arithmetic wall explodes as sequence length grows into the 4K–16K long-context regime.
- **Exact Quantitative Failure (`breaks_at` $N \ge 128$ vs. NTT, $N \ge 64$ vs. FFT):**
  - At $N = 1024$: `9.26 ms` (`2.91x` slower than Exact NTT, `296.4x` slower than FFT).
  - At $N = 4096$: `116.04 ms` (`13.61x` slower than Exact NTT, `880.8x` slower than FFT).
  - At $N = 16384$: **`2,067.69 ms`** (**`119.63x`** slower than Exact NTT `17.28 ms`, **`3,502.8x`** slower than FFT `0.59 ms`).

---

## 2. `[NOT PROMISING]` Unbatched Float64 FFT for Exact High-Dynamic-Range Integer Convolution

- **Design:** Use standard IEEE-754 `float64` Cooley-Tukey FFT (`np.fft.rfft` / `irfft`) and round to the nearest integer.
- **Failure Mode:** `float64` has only a 53-bit significand ($2^{53} \approx 9.01 \times 10^{15}$). Even on small inputs (`[0, 200]`), rounding drift grows monotonically from `1.16e-10` ($N = 64$) to `5.96e-08` ($N = 16384$). Once sequence products accumulate above $2^{53}$ (e.g., inputs in `[0, 5e7]` at $N = 4096$), rounding corrupts exact integer outputs permanently.
- **Exact Quantitative Failure (`breaks_at` dynamic range $\ge 5 \times 10^7$ at $N = 4096$):**
  - `Float64 FFT` integer error = **`553`** (silent data corruption) vs. **`0`** (bit-exact) for `NTT` over $\mathbb{Z}_{998244353}$.

---

## 3. `[NOT PROMISING]` Pure Karatsuba Recursion Down to Small Leaf (`leaf_size = 32`)

- **Design:** Recursively split polynomials with 3 sub-multiplications down to `leaf_size = 32` for $N = 16384$.
- **Failure Mode:** Even though Karatsuba reduces asymptotic multiplications from $O(N^2)$ to $O(N^{\log_2 3}) \approx O(N^{1.585})$, recursing to `leaf_size = 32` triggers $3^9 = 19{,}683$ Python recursive frames and array allocations, running **slower** than Naive ($1,443.7\text{ ms}$ vs. $827.6\text{ ms}$ in fast-cache runs) and **`76x` slower** than Exact NTT (`17.28 ms`). Raising `leaf_size = 256` recovers a `1.56x` speedup over Naive at $N = 16384$ (`1,325.5 ms` vs. `2,067.7 ms`), but still trails NTT by **`76.7x`**.

---

## 4. `[NOT PROMISING]` Unbatched Python-Loop Overlap-Save FFT

- **Design:** Implement Overlap-Save block FFT with a Python `while` loop calling `np.fft.rfft`/`irfft` one block at a time for $L = 128$, $N = 16384$ (128 separate FFT calls).
- **Failure Mode:** Per-call Python dispatch and buffer allocation overhead (`1.31 ms`) overwhelms the $O(N \log L)$ theoretical savings, making it **`1.70x` slower** than a single Full-Sequence FFT (`0.77 ms`).
- **Resolution:** Zero-copy strided 2D block view (`as_strided`) + a single batched `np.fft.rfft(blocks, axis=1)` call drops Overlap-Save to **`0.31 ms`** at $N = 16384, L = 128$ (**`2.45x` faster than Full FFT `0.76 ms`** with `1.60e-14` max error).
