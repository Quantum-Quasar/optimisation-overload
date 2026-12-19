# Bluestein's Chirp-Z Transform (`O(N log N)` Arbitrary-Length Exact DFT)

**Lab:** `frontier-opt-r12-fft-bluestein-chirp-z-arbitrary`

Eliminates the $\mathcal{O}(N^2)$ naive DFT fallback on prime and arbitrary sequence lengths by applying Bluestein's polarization identity:
$$n \cdot k = \frac{n^2 + k^2 - (k - n)^2}{2} \implies X[k] = W^{k^2/2} \sum_{n=0}^{N-1} \bigl(x[n]\, W^{n^2/2}\bigr)\, W^{-(k-n)^2/2},$$
converting **any** length-$N$ DFT (or general $z$-plane spiral Chirp-Z Transform) into a circular convolution of power-of-2 length $M = 2^{\lceil \log_2(2N-1) \rceil} \in [2N-1, 4N)$, evaluated via a from-scratch iterative Radix-2 Cooley–Tukey FFT (zero `np.fft` calls in the core).

---

## 1. Formal Verification (`proofs.lean`)

`proofs.lean` compiles cleanly in pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`) with **13 formal theorems**:

| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| 1 | `bluestein_polarization_exact` | Exact identity `2 * n * k = n^2 + k^2 - (n - k)^2` for all `n, k : Int` |
| 2 | `bluestein_polarization_symm` | Symmetric lag identity `2 * n * k = n^2 + k^2 - (k - n)^2` (`b[m] = b[-m]`) |
| 3 | `no_wraparound_aliasing_pos_neg` | `M ≥ 2*N - 1` guarantees strict disjointness `d1 < M - d2` of positive and negative lags |
| 4 | `circular_conv_index_range` | Positive lags land in `[0, N)` and negative lags land in `[N, M)` with zero overlap |
| 5 | `pow2_ge_one` | `1 ≤ 2^e` for all `e : Nat` |
| 6 | `bluestein_pad_bounds` | Minimal power-of-2 pad satisfies `2*N - 1 ≤ M ∧ M < 4*N` |
| 7 | `bluestein_beats_naive_dft` | Parametric complexity collapse: `4 * N * logM < N^2` whenever `4 * logM < N` |
| 8 | `prime_1009_complexity_collapse` | Concrete prime `N = 1009`: `15 * (3 * 2048 * 11) < 1009^2` |
| 9 | `cint_conj_involutive` | `conj (conj z) = z` on Gaussian integers |
| 10 | `cint_conj_mul` | `conj (a * b) = conj a * conj b` (foundation of conjugate Bluestein IDFT) |
| 11 | `cint_normSq_mul` | `normSq (a * b) = normSq a * normSq b` (unit-modulus chirp preserves energy) |
| 12 | `cint_normSq_conj` | `normSq (conj z) = normSq z` |
| 13 | `fft_butterfly_parseval_exact` | Exact Radix-2 butterfly Parseval identity: `|a+b|^2 + |a-b|^2 = 2(|a|^2 + |b|^2)` |

---

## 2. Empirical Prime-Length Benchmarks (`sim.py`)

| Prime $N$ | Pad $M$ | Max Err vs Naive | Max Err vs `np.fft` | Round-Trip Err | Parseval Rel Err | FLOP Speedup | Wall Time (Naive $\to$ Bluestein) | Wall Speedup |
|-----------|---------|------------------|---------------------|----------------|------------------|--------------|-----------------------------------|--------------|
| `257` | `1024` | `3.24e-12` | `5.56e-14` | `2.44e-15` | `2.21e-16` | **3.25x** | `4.81 ms -> 0.61 ms` | **7.8x** |
| `509` | `1024` | `5.68e-12` | `6.79e-14` | `2.96e-15` | `2.08e-16` | **12.50x** | `19.58 ms -> 0.81 ms` | **24.2x** |
| `1009` | `2048` | `1.70e-11` | `1.02e-13` | `3.58e-15` | `2.19e-16` | **22.48x** | `197.06 ms -> 0.69 ms` | **284.7x** |
| `2003` | `4096` | `5.02e-11` | `1.87e-13` | `3.64e-15` | `0.00e+00` | **40.84x** | `320.44 ms -> 1.99 ms` | **160.8x** |

---

## 3. Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
