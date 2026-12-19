# Graveyard: Rejected & Failed Designs

Quantitative record of naive spectral algorithms that fail numerical accuracy, multiplicity resolution, or scalability.

## 1. Vanilla 3-Term Lanczos Without Reorthogonalization (`[NOT PROMISING]`)
- **Idea:** Rely on exact-arithmetic 3-term orthogonality (`w = A q_j - alpha_j q_j - beta_j q_{j-1}`) to avoid storing or orthogonalizing against prior Krylov vectors.
- **Failure Mode:** As proved by Paige (1971), as soon as the first Ritz pair converges to $O(\sqrt{\epsilon_{\text{mach}}})$, finite-precision rounding amplifies components along already-converged eigenvectors, causing catastrophic **loss of orthogonality** ($\|Q^T Q - I\|_F = \mathbf{9.373}$ at $N=512, m=60$) and **`4` spurious ghost copies of $\lambda_1 = 120.0$** in the Ritz spectrum — producing **`331.8%` relative error (`3.318`)** on the true top-8 eigenvalues.

## 2. Single-Pass Classical Gram-Schmidt (CGS-1) Reorthogonalization (`[NOT PROMISING]`)
- **Idea:** Perform only one pass of `W = W - Q (Q^T W)` instead of two-pass DGKS double Gram-Schmidt to save $2\times$ reorthogonalization FLOPs.
- **Failure Mode:** When $W$ suffers near-cancellation against `Q_hist` (common near invariant subspace convergence), a single CGS pass loses orthogonality proportional to $\kappa(W) \cdot \epsilon_{\text{mach}}$ (degrading $\|Q^T Q - I\|_F$ from $10^{-14}$ to $10^{-7}$–$10^{-5}$). Because full reorthogonalization is only $O(m^2 N) \ll O(m N^2)$ (Theorem 10), skipping the second BLAS-3 pass saves `< 4%` total FLOPs at $N=2048$ while sacrificing 7+ digits of orthogonality.

## 3. Single-Vector Reorthogonalized Lanczos (`b = 1`) on Degenerate Spectra (`[NOT PROMISING]`)
- **Idea:** Use `block_size = 1` with full reorthogonalization to minimize Krylov steps per dimension.
- **Failure Mode:** Two independent bottlenecks: (a) in exact arithmetic, a single-vector Krylov subspace $\mathcal{K}_m(A, v)$ can capture at most **1** eigenvector per degenerate eigenspace (missing the second copy of our multiplicity-2 cluster $\lambda_4 = \lambda_5 = 50.0$ unless numerical noise breaks degeneracy); (b) `A @ q_j` executes memory-bound BLAS-2 GEMV (`1` vector per matrix read) instead of BLAS-3 GEMM (`b = 8` vectors per matrix read), forfeiting up to `8×` memory bandwidth reuse on dense Hessians.

## 4. Full Dense Eigendecomposition `np.linalg.eigh` (`[NOT PROMISING]` for Top-$k$ Spectra)
- **Idea:** Materialize the full $N \times N$ Hessian/covariance matrix and call LAPACK `dsyevd` (`np.linalg.eigh`), then slice the top `k = 8` eigenvalues.
- **Failure Mode:** Scales as $\frac{10}{3} N^3$ FLOPs and $O(N^2)$ memory even when only `k = 8` eigenpairs are needed. At $N = 2048$, `eigh` takes **`2,212.66 ms`** vs **`61.35 ms`** for dense Block Lanczos (**`36.07×` slower**, **`57.7×` more FLOPs**) and **`15.57 ms`** for matrix-free HVP Block Lanczos (**`142×` slower**, **`956.2×` more FLOPs**).
