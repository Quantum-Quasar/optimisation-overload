# Falsification Graveyard — Rejected Naive Designs

All dead ends below were quantitatively tested in `sim.py` (`64×256 @ 256×64`, `seed=42`, IEEE-754 FP64 target `< 1e-15` relative Frobenius error).

## 1. `[NOT PROMISING]` Full `S × S` Outer-Product Ozaki-I Without Triangular Pruning
- **Design**: Execute all `S^2 = 81` INT8 slice-GEMMs for `S = 9` (`7` bits/slice) instead of pruning `i + j >= S`.
- **Failure Mode**: Wastes `36` redundant low-order cross-terms (`44.4%` of total INT8 Tensor Core compute) whose scale `<= 2^{-63} = 1.08e-19` lies `~1000×` below FP64 machine epsilon (`2.22e-16`).
- **Measured Impact**: Relative Frobenius error is identical (`5.305e-16` full vs `5.304e-16` triangular-pruned), while modeled effective throughput collapses to **`0.26×` native FP64 on H100-SXM** and **`0.99×` on B200-SXM** (net slowdown!).
- **`breaks_at`**: `i + j >= S` (`36 / 81` GEMMs wasted at `S = 9`; `45 / 100` wasted at `S = 10`).

## 2. `[NOT PROMISING]` Under-Sliced (`S = 5`) or Over-Pruned (`i + j < S - 4`) Ozaki-I
- **Design**: Attempt to match Ozaki-II's `15–16` GEMM budget inside Ozaki-I by cutting slices to `S = 5` (`5*6/2 = 15` GEMMs) or aggressively pruning `i + j < 5` from `S = 9`.
- **Failure Mode**: Only `5 × 7 = 35` mantissa bits survive (`2^{-35} = 2.91e-11`), falling 18 bits short of FP64's 53-bit significand.
- **Measured Impact**: Relative Frobenius error explodes to **`3.596e-10`** (`max_rel_err = 3.905e-07`), failing FP64 parity by over `5` orders of magnitude.
- **`breaks_at`**: `b * cutoff < 53` bits (`S <= 7` at `7` bits/slice).

## 3. `[NOT PROMISING]` Ozaki-II CRT with Insufficient Moduli (`P = 12`)
- **Design**: Reduce Ozaki-II modular GEMM count from `P = 16` to `P = 12` pairwise coprime moduli `<= 256` (`log2(M) = 94.76` bits) while keeping full `53`-bit integer mantissas.
- **Failure Mode**: Exact integer products require `|C_int| <= K * 2^{106}` (`~114` bits at `K = 256`). Because `94.76 < 115`, the true integer sum wraps around `M`, causing catastrophic CRT aliasing.
- **Measured Impact**: Relative Frobenius error jumps to **`1.000e+00`** (`max_rel_err = 1.155e+00`, 100% corrupted output).
- **`breaks_at`**: `log2(∏ m_p) <= 2*beta + log2(K) + 1` (`P <= 14` for `beta = 53, K = 256`).

## 4. `[NOT PROMISING]` Unmitigated Ozaki-II Uniform Row Scaling on Extreme Cancelling Outlier Rows (`1e12` + `1e0`)
- **Design**: Apply single-exponent per-row `53`-bit integer quantization (`Ozaki-II-CRT(P=18)`) directly to matrices containing a `10^{12}` outlier pair that cancels to `O(1)` in the dot product (`A[0,0]=1e12, A[0,1]=-1e12`).
- **Failure Mode**: Row exponent `e_A[0] = 40` shifts the `O(1)` entries down by `40` bits inside the `53`-bit integer grid, leaving only `~13` bits of precision after cancellation.
- **Measured Impact**: `max_rel_err` degrades to **`9.921e-05`** (vs **`1.477e-12`** for adaptive `12`-slice Ozaki-I EFT, a `6.7×10^7×` precision gap on the cancelling entry).
- **`breaks_at`**: Per-row dynamic range `max_k |A[i,k]| / min_relevant |A[i,k]| > 2^{15}` under catastrophic cancellation; requires outlier-splitting or adaptive Ozaki-I fallback.
