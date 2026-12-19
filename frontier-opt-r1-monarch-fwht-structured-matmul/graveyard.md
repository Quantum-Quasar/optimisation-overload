# Falsification Graveyard — `Monarch-FWHT Structured Matmul`

Documented naive structured-matrix implementations and compression attempts tested and rejected due to asymptotic FLOP blowup, Python/einsum dispatch overhead, or spectral incompressibility.

---

## 1. `[NOT PROMISING]` Explicit Dense Sylvester Hadamard Matmul (`H_N @ x`)
- **Design:** Materialize the $N \times N$ Sylvester Hadamard matrix $H_N \in \{\pm 1\}^{N \times N}$ and run dense GEMM (`X @ H_N.T`).
- **Theoretical Failure:** Executes $N^2$ multiply-accumulates (`16,777,216` MACs at `N=4096`) and stores $8 N^2$ bytes (`128 MB` in float64) for a transform that requires **zero multiplications** and only $N \log_2 N$ additions/subtractions (`fwht_flop_strict_dominance`).
- **Observed Quantitative Failure (`sim.py`, `N=4096, batch=32`):**
  - `341.3×` more arithmetic operations (`16,777,216` MACs vs `49,152` adds/subs).
  - `4.10×` slower wall-clock execution (`16.618 ms` dense vs `4.051 ms` FWHT).
- **Breaks at:** `N >= 1024`, where memory bandwidth to stream the dense $H_N$ matrix dominates compute.

## 2. `[NOT PROMISING]` Monarch Projection on Unstructured i.i.d. Gaussian Dense Matrices
- **Design:** Take an arbitrary unstructured random dense matrix $W_{ij} \sim \mathcal{N}(0, 1)$ and project it onto $M = P B_2 P^\top B_1$ via closed-form rank-1 block SVD.
- **Theoretical Failure:** A Monarch matrix has $2 N^{3/2}$ degrees of freedom vs $N^2$ for an i.i.d. Gaussian matrix. By Marchenko-Pastur / Eckart-Young, the top-1 singular value of each $m \times m$ Gaussian subblock captures only $\approx 4/m$ of the Frobenius energy (relative error $\sqrt{1 - O(1/m)} \to 1$).
- **Observed Quantitative Failure (`sim.py`):**
  - Relative Frobenius error climbs from **`0.7892`** (`N=64, m=8`) to **`0.8871`** (`N=256`), **`0.9413`** (`N=1024`), and **`0.9700`** (`N=4096, m=64`) — losing `>94%` of signal norm.
- **Breaks at:** Post-hoc compression of unstructured full-rank weights without Monarch-aware training or structured/Kronecker/FFT/Hadamard inductive bias.

## 3. `[NOT PROMISING]` `np.einsum` Monarch Contraction Without Batched BLAS GEMM
- **Design:** Implement `MonarchMatrix.matvec` via `np.einsum("brk,sbk->sbr", B1, x_blk)` and `np.einsum("rcb,srb->src", B2, z)` instead of contiguous batched `np.matmul` (`@`).
- **Observed Quantitative Failure (`sim.py`, `N=4096, batch=32`):**
  - `np.einsum` took `8.816 ms` (`1.91×` speedup over dense), whereas contiguous batched `np.matmul` (`@`) ran in **`2.633 ms`** (**`18.53×` speedup** over dense) — a **`3.35×` loss** purely from non-contiguous stride layout and `einsum` dispatch overhead.
- **Breaks at:** All sizes `N >= 64`; structured matmul requires contiguous `[batch_blocks, B, m] @ [batch_blocks, m, m]` layout to hit BLAS `DGEMM`.

## 4. `[NOT PROMISING]` Small-Dimension (`N <= 256`) Python-Loop FWHT vs Native BLAS GEMM
- **Design:** Use pure-NumPy stage-loop FWHT for tiny dimensions `N = 64..256` where dense `H_N` fits entirely inside L1/L2 cache and BLAS executes a single C call.
- **Observed Quantitative Failure (`sim.py`):**
  - At `N = 64`, Python loop overhead makes FWHT `0.046 ms` vs `0.010 ms` dense (`0.21×` speedup); crossover occurs at `N >= 1024` (`1.80×` at `1024`, `3.00×` at `2048`, `4.10×` at `4096`).
- **Breaks at:** `N <= 512` in pure Python/NumPy without a fused C/CUDA butterfly kernel.
