# Graveyard: Rejected Naive Post-Training Quantization Designs

Each entry records a naive quantization or Hessian-inversion design that fails quantitatively compared to Cholesky-Factored Blockwise GPTQ (`IST-DASLab/gptq`).

---

## 1. `[NOT PROMISING]` Naive Round-To-Nearest (RTN) 3-Bit & 4-Bit Quantization
- **Idea:** Quantize every weight independently to its nearest grid point without compensating remaining weights via the layer Hessian `H = 2 X X^T`.
- **Breaks At:** 3-bit and 4-bit quantization on correlated LLM hidden states with outlier channels.
- **Quantitative Failure Mode:**
  - On `d_in = 256, d_out = 256, N_calib = 1024`, RTN suffers **`7.00×` higher 4-bit output MSE** (`2.613e-2` vs `3.733e-3` for GPTQ; **`7.64×`** vs `3.418e-3` for Act-Order GPTQ) and **`6.74×` higher 3-bit output MSE** (`1.156e-1` vs `1.715e-2` for GPTQ; **`7.34×`** vs `1.574e-2` for Act-Order GPTQ).
  - Formally proven in `gptq_strictly_dominates_rtn`: whenever off-diagonal Hessian correlation `b ≠ 0`, uncompensated RTN is strictly suboptimal.

## 2. `[NOT PROMISING]` Per-Row Greedy OBQ (`O(d_row · d_col^3)`) Without Shared Cholesky
- **Idea:** Run Optimal Brain Quantization independently per output row, maintaining a separate greedy column order and a separate `d_col × d_col` Schur-complement inverse matrix for each of the `d_row` rows.
- **Breaks At:** Large LLM layers (`d_row = d_col = 4096..16384`), where `d_row`-way redundant `O(d_col^3)` inverse updates blow up total quantization complexity to `O(d_row · d_col^3)` (`O(d^4)` for square layers).
- **Quantitative Failure Mode:**
  - Formally proven in `obq_vs_gptq_128x_collapse_at_256`: even at `d_row = d_col = 256`, OBQ requires **`128×`** more operations (`256^4` vs `2 · 256^3`) than GPTQ's single shared Cholesky factor (`O(d_col^3 + d_row · d_col^2)`). At `d = 4096`, the blowup is **`2,048×`**.

## 3. `[NOT PROMISING]` Undamped Cholesky Inversion (`lambda = 0`) on Rank-Deficient Calibration `X`
- **Idea:** Invert `H = 2 X X^T` directly via `cholesky(H)` without diagonal dampening `lambda = 0.01 * mean(diag(H))`.
- **Breaks At:** Any layer with dead channels, collinear features, or `N_calib < d_in` (rank-deficient `X`), where `H` has zero eigenvalues.
- **Quantitative Failure Mode:**
  - Verified in `test_damping_stabilizes_rank_deficient_hessian`: `np.linalg.cholesky(H_undamped)` immediately throws `LinAlgError` (non-positive-definite matrix) on rank-12 activations in `d_in = 64`, whereas `percdamp = 0.01` restores strict positive-definiteness (`min_eig > 0`) and exact `U^T U == H^{-1}` (`< 1e-10`).

## 4. `[NOT PROMISING]` Unblocked Sequential Per-Column GPTQ (BLAS-2 Memory-Bound Updates)
- **Idea:** Apply rank-1 outer-product updates `W[:, i+1:] -= outer(err_i, U[i, i+1:])` across the entire remaining matrix after every single column `i`.
- **Breaks At:** Moderate-to-large layers (`d >= 512`), where repeated full-matrix read/write sweeps saturate memory bandwidth.
- **Quantitative Failure Mode:**
  - At `d_in = 512, d_out = 512`, sequential GPTQ takes **`449.9 ms`** vs **`109.3 ms`** for Blocked Lazy-Batch GPTQ (`B = 64`, **`4.12×` slower**) despite producing **bit-identical** quantized weights (`|Q_blk - Q_seq| = 0.0`).
