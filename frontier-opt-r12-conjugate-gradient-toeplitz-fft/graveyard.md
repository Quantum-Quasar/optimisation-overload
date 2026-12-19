# Graveyard — Rejected Naive Designs for SPD Toeplitz Linear Systems

All quantitative failure modes below are deterministically reproduced in `sim.py` and verified by `verify.py`.

---

## 1. `[NOT PROMISING]` Dense $O(N^3)$ Cholesky Factorization (`dense_cholesky`)
- **Idea:** Materialize the full $N \times N$ Toeplitz matrix $T$ and solve $T x = b$ via standard LAPACK Cholesky (`cho_factor` + `cho_solve`).
- **Why it breaks (`breaks_at`: $N \ge 4096$ latency wall / $N \ge 8192$ HBM/RAM wall):** Time scales cubically $O(N^3)$ and memory quadratically $O(N^2)$ (`134.22 MB` at $N=4096$, `536.9 MB` at $N=8192$, `8.59 GB` at $N=32768$ for a single matrix).
- **Verified metrics ($N=4096$, KMS $\rho=0.96$):** Dense Cholesky takes **`2,901.05 ms`** and **`134.22 MB`**, whereas Tony Chan Circulant-Preconditioned FFT-CG solves the exact same system to `3.87e-14` relative error in **`3.23 ms`** (**`899×` faster**) and **`131 KB`** (**`1024×` less memory**).

## 2. `[NOT PROMISING]` Unpreconditioned FFT-Toeplitz Conjugate Gradient (`fft_cg_none`)
- **Idea:** Use exact $O(N \log N)$ FFT-Toeplitz matvecs inside Conjugate Gradient without a circulant preconditioner.
- **Why it breaks (`breaks_at`: ill-conditioned kernels such as KMS $\rho \ge 0.95$ or Matérn-3/2 with large lengthscale):** Without spectral clustering, CG iteration count grows as $O(\sqrt{\kappa(T)})$ with $N$: `199 -> 417 -> 586` iterations on KMS ($\rho=0.96$) and hits the `600`-iteration cap on Matérn-3/2, wasting `145.26 ms` at $N=4096$ vs **`3.23 ms`** (`8` iterations) for Chan PCG and **`0.54 ms`** (`3` iterations) for Strang PCG.

## 3. `[NOT PROMISING]` Unpadded $N$-Length Circulant FFT Matvec (`unpadded_circulant_graveyard_matvec`)
- **Idea:** Skip zero-padding to $2N$ and multiply `rfft(t) * rfft(x)` at native length $N$ to save 2× FFT size.
- **Why it breaks (`breaks_at`: any $N \ge 3$ with non-circulant Toeplitz decay):** Cyclic wrap-around aliases $t_{N - |i-j|}$ onto off-diagonal entries $(i, j)$, destroying exactness.
- **Verified witness ($N=128$):** Produces **`4.113`** max absolute error vs dense `T @ x` (compared to **`2.22e-15`** for exact $2N$ zero-padded circulant embedding). Formally falsified by Lean 4 theorem `unpadded_circulant_aliasing_witness`.
