# Falsification Graveyard: Rejected Naive Orthogonalization Designs (`PolarExpress-SYRK`)

All designs below are evaluated on deterministic $256 \times 256$ ill-conditioned matrices ($\sigma \in [1/\kappa, 1]$, $\kappa \in \{10, 10^2, 10^3, 10^4\}$) with target spectral error $\|X - U V^T\|_2 \le 10^{-2}$.

---

## 1. `[NOT PROMISING]` Muon Fixed 5-Step Quintic (`3.4445x - 4.7750x^3 + 2.0315x^5`, Naive GEMM)

- **Design:** Apply Jordan et al. (2024)'s fixed heuristic quintic polynomial 5 times using general GEMMs (`5 * 6n^3 = 30n^3` FLOPs).
- **Failure Mode:** Because $a + b + c = 0.701 \ne 1$, $\sigma = 1$ is **not a fixed point** (Lean Theorem 4, `fixed_point_at_one_iff`). Singular values oscillate in `[0.68, 1.13]` even on well-conditioned matrices ($\kappa = 10$), and small singular values at $\kappa = 10^3..10^4$ fail to lift.
- **Exact Quantitative Failure (`breaks_at` all $\kappa \ge 10$ for $\epsilon = 10^{-2}$):**
  - $\kappa = 10$: spectral error = **`0.318`** (`[0.6819, 1.1343]`), `503.3M` FLOPs — vs. `PolarExpress-SYRK` **`1.54e-4`** in **3 steps** (`201.3M` FLOPs, `2.50x` fewer FLOPs).
  - $\kappa = 10^2$: spectral error = **`0.318`** — vs. `PolarExpress-SYRK` **`1.23e-6`** in **5 steps** (`258,800x` lower error, `33.3%` fewer FLOPs).
  - $\kappa = 10^3$: spectral error = **`0.530`** (`[0.4705, 1.2023]`) — vs. `PolarExpress-SYRK` **`9.17e-4`** (`578x` lower error, `20.0%` fewer FLOPs).
  - $\kappa = 10^4$: spectral error = **`0.952`** (`[0.0485, 1.2024]`) — near-total collapse on small singular values.

---

## 2. `[NOT PROMISING]` Standard Cubic Newton-Schulz (`(3x - x^3) / 2`)

- **Design:** Repeat the classic degree-3 Newton-Schulz polynomial using naive GEMMs (`4n^3` FLOPs/step).
- **Failure Mode:** Slow linear burn-in ($p'(0) = 1.5$) when $\sigma_{\min} = 1/\kappa \ll 1$, requiring $\Theta(\log \kappa)$ iterations before entering the quadratic convergence basin near `1`.
- **Exact Quantitative Failure (`breaks_at` $\kappa \ge 10^2$):**
  - $\kappa = 10^2$: **14 iterations**, `939.5M` FLOPs (**`2.80x`** more FLOPs than `PolarExpress-SYRK`'s `335.5M`).
  - $\kappa = 10^3$: **19 iterations**, `1,275.1M` FLOPs (**`3.17x`** more FLOPs than `PolarExpress-SYRK`'s `402.7M`).
  - $\kappa = 10^4$: **25 iterations**, `1,677.7M` FLOPs (**`3.12x`** more FLOPs than `PolarExpress-SYRK`'s `536.9M`).

---

## 3. `[NOT PROMISING]` Standard Quintic Newton-Schulz (`(15x - 10x^3 + 3x^5) / 8`, Naive GEMM)

- **Design:** Fixed degree-5 Taylor-optimal Newton-Schulz polynomial around $\sigma = 1$ with naive general GEMMs (`6n^3` FLOPs/step).
- **Failure Mode:** Maximizes local order at `1` (`p'(1) = p''(1) = 0`) at the expense of global slope near `0` ($p'(0) = 1.875$ vs. Polar Express's Remez-optimal steep lift), wasting `2x` more iterations on ill-conditioned spectra plus `50%` extra FLOPs per step from general GEMM.
- **Exact Quantitative Failure (`breaks_at` $\kappa \ge 10^2$):**
  - $\kappa = 10^2$: **9 iterations**, `906.0M` FLOPs (**`2.70x`** more FLOPs than `PolarExpress-SYRK`).
  - $\kappa = 10^3$: **13 iterations**, `1,308.6M` FLOPs (**`3.25x`** more FLOPs than `PolarExpress-SYRK`).
  - $\kappa = 10^4$: **16 iterations**, `1,610.6M` FLOPs (**`3.00x`** more FLOPs than `PolarExpress-SYRK`).

---

## 4. `[NOT PROMISING]` Naive Python `tril_indices` + C-Order SYRK Wrapper

- **Design:** Call `scipy.linalg.blas.dsyrk` on a C-order matrix and mirror the lower triangle via Python `np.tril_indices(n, k=-1)` fancy indexing on every step.
- **Failure Mode:** Although mathematically `33.3%` fewer FLOPs (`4n^3` vs. `6n^3`), C-to-Fortran copy overhead and Python $O(n^2)$ index-array allocation add `~8–10 ms/step` at $n = 512$, erasing BLAS `DSYRK`'s **`2.33x`** raw kernel speedup (`3.48 ms` `dsyrk` vs. `8.12 ms` `dgemm`).
- **Resolution:** Keeping `W` and the mirrored Gram buffer `A_full` in Fortran-contiguous layout (`order="F"`) and fusing `M_upper = blas.dsyrk(c, A_full, beta=b, c=A_upper, overwrite_c=1)` eliminates extra copies and achieves `90.27 ms` (`1.09x` faster than Exact SVD, `1.30x` faster than Quintic NS, `1.38x` faster than Cubic NS on $512 \times 512$, $\kappa = 10^3$).
