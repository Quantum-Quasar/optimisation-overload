# Falsification Graveyard — Rejected Naive Designs

All dead ends below were quantitatively verified in `sim.py` (`N = 128`, FP64 componentwise target `< 1e-12`).

## 1. `[NOT PROMISING]` Unguarded Gauss 3M-FormA Under Same-Side Norm Skew (`||A|| >> ||B||` and `||C|| >> ||D||`)
- **Design**: Unconditionally apply `Im = (A + B)(C + D) - AC - BD` without checking Higham's amplification factor.
- **Failure Mode**: When `||A|| / ||B|| = r` and `||C|| / ||D|| = r`, `M_1 = AC` and `M_3 = (A+B)(C+D)` scale as `O(r^2)` while the true imaginary part `AD + BC` scales as `O(r)`. Subtracting `M_3 - M_1 - M_2` cancels `log10(r)` significant digits.
- **Measured Impact (FP64, `N = 128`)**:
  - `r = 1e4`: `Im rel_err = 3.857e-12` (breaches `< 1e-12`)
  - `r = 1e8`: `Im rel_err = 3.876e-08` (`8` digits lost)
  - `r = 1e12`: `Im rel_err = 3.891e-04` (`12` digits lost — vs `0.000e+00` for Higham-3M fallback)
- **`breaks_at`**: `r >= 10^4` in FP64 (`amp_A_im >= 10^4`).

## 2. `[NOT PROMISING]` Fixed Asymmetric 3M-FormB Under Opposite-Side Norm Skew (`||A|| >> ||B||` and `||D|| >> ||C||`)
- **Design**: Hard-code asymmetric Form B (`K_1 = A(C+D), K_2 = (A+B)D, K_3 = (B-A)C`, `Re = K_1 - K_2`) across all inputs.
- **Failure Mode**: Under opposite-side skew (`||A||/||B|| = r`, `||D||/||C|| = r`), `K_1` and `K_2` are both `O(r^2)` while `Re = AC - BD` is `O(r)`, causing catastrophic cancellation in `Re = K_1 - K_2` — even though Form A solves this exact regime with **zero** cancellation!
- **Measured Impact (FP64, `N = 128`, `r = 1e12`)**: Form B `Re rel_err = 3.767e-04` vs **`5.444e-16`** for Higham-3M (which automatically selects `3M-FormA` and retains the full 25% GEMM reduction!).
- **`breaks_at`**: Opposite-side skew `r >= 10^4` in FP64.

## 3. `[NOT PROMISING]` Unguarded FP32 3M on Moderate Same-Side Skew (`r = 1e4`)
- **Design**: Deploy unguarded 3M-FormA in FP32 (`24`-bit mantissa) for neural layers with moderate real/imag scale imbalance `r = 1e4`.
- **Failure Mode**: `r = 1e4` amplifies rounding error by `~10^4×` on top of FP32's `1.19e-7` machine epsilon, destroying ~4 of FP32's 7 decimal digits.
- **Measured Impact (`N = 128`, FP32)**: Unguarded 3M-FormA `Im rel_err = 2.010e-03` vs **`2.079e-07`** for 4M (`9,668×` worse).
- **`breaks_at`**: Same-side skew `r >= 10^2` in FP32 (and `r >= 10` in FP16/BF16).

## 4. `[NOT PROMISING]` Memory-Bound Tiny-Matrix 3M (`N < 64` or Unfused Allocation Overhead)
- **Design**: Apply 3M with separate Python/NumPy temporary buffer allocations (`A+B`, `C+D`, `M1`, `M2`, `M3`) on small matrices (`N <= 256` in cache-thrashing regimes).
- **Failure Mode**: While 3M strictly reduces total FLOPs for all `N >= 2` (Lean 4 Theorem 11), `5 N^2` unfused memory passes (3 more than 4M) can erase the 25% compute win when arithmetic intensity `N / 6` is low (e.g., `N = 256` measured `0.97×` unfused vs **`1.26×` at `N = 512`** and **`1.31×` at `N = 1024`**).
- **`breaks_at`**: Unfused `N <= 256` on memory-bandwidth-limited CPU loops; requires fused epilogue or `N >= 512`.
