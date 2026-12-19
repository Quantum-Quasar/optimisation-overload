# Graveyard: Failed & Suboptimal Parallelization Attempts for 2D Loop-Carried Recurrences

## 1. Naive Inner-`j` Loop Parallelization (Data Race / Silent Numerical Corruption)
- **Attempt:** Vectorizing or threading the inner `j` loop directly (e.g., `#pragma omp parallel for` or NumPy row slicing `U[i, 1:-1] = 0.25 * (U[i-1, 1:-1] + U[i+1, 1:-1] + U[i, :-2] + U[i, 2:] - h2 * F[i, 1:-1])`).
- **Why it fails:** The recurrence carries a loop-carried West dependence $(0, 1)$: cell $(i, j)$ requires the *newly updated* value at $(i, j-1)$. Parallelizing `j` reads stale values from the previous sweep, silently turning Gauss-Seidel into a hybrid Jacobi-Gauss-Seidel scheme (or producing nondeterministic thread races in OpenMP/CUDA).
- **Measured failure in `sim.py` (`gauss_seidel_naive_inner_parallel_broken` on `128x128`):** Maximum absolute error vs. exact Gauss-Seidel is **`9.8820e-01`** (catastrophic silent corruption vs. **`0.0e+00`** for polyhedral wavefront).

## 2. Naive Non-Skewed Rectangular Tiling (Tile-Frontier Deadlock / Serialization)
- **Attempt:** Partitioning the `(i, j)` iteration space into `B x B` rectangular tiles and attempting to schedule tiles row-by-row or column-by-column in parallel without skewing.
- **Why it fails:** Every tile `(ti, tj)` depends on both `(ti - 1, tj)` (North) and `(ti, tj - 1)` (West). Executing tiles along rows violates the `(0, 1)` inter-tile dependence; locking on tile completion without skewing the tile schedule `T_tile(ti, tj) = ti + tj` either deadlocks (if circularly awaited) or collapses back into strictly sequential tile execution.
- **Resolution:** Apply the unimodular skewing schedule `T(i, j) = i + j` (either at the element level or tile level) so all tiles/elements on hyperplane `t` have zero mutual dependences (`zero_intra_wavefront_hazards` in `proofs.lean`).

## 3. Anti-Diagonal 2D Memory-Stride Overhead (Solved by Contiguous Diagonal Packing)
- **Attempt:** Indexing anti-diagonal slices directly into a 2D row-major array `dp[i_idx, j_idx]` (`smith_waterman_wavefront_strided`).
- **Why it is suboptimal:** Consecutive elements `(i, j)` and `(i + 1, j - 1)` along an anti-diagonal sit `N - 1` elements apart in row-major memory. Fancy indexing `dp[i_idx, j_idx]` forces non-contiguous gather/scatter loads and stores, defeating hardware prefetchers and SIMD unit-stride loads.
- **Measured impact in `sim.py` (`512x512` Smith-Waterman DP):**
  - Sequential Python baseline: `62.01 ms`
  - Strided 2D wavefront (`dp[i_idx, j_idx]`): `51.25 ms` (`1.21x` speedup — severely throttled by gather/scatter overhead)
  - **Contiguous Diagonal-Packed Wavefront (`smith_waterman_wavefront_packed`):** Stores the last two anti-diagonals (`d_prev2`, `d_prev1`) in contiguous 1D rings of size `O(M)` and reverses `seq_b` once, converting all reads/writes into unit-stride 1D slices. Wall-clock time drops to **`22.00 ms`** (**`2.82x` faster than sequential**, **`2.33x` faster than strided wavefront**, `0.0e+00` diff, and `O(min(M, N))` working memory).
  - For 2D Gauss-Seidel (`512x512`), exploiting the constant flat anti-diagonal stride `N - 1` via zero-copy NumPy slice views (`U_flat[start:end:N-1]`) avoids fancy-index copy allocation entirely, achieving **`15.24 ms`** vs. `114.14 ms` sequential (**`7.49x` speedup**, `0.0e+00` diff).

## 4. Naive Sequential Nested Loops ($O(M N)$ Critical-Path Wall)
- **Attempt:** Executing `for i in range(M): for j in range(N): ...` sequentially because the compiler cannot auto-vectorize loops with `(1, 0)` and `(0, 1)` dependences.
- **Why it is suboptimal:** Sequential execution imposes a critical-path depth of $M \cdot N$ (`262,144` steps at `512x512`), leaving `> 99.6%` of SIMD lanes / GPU warps idle. Polyhedral skewing collapses the critical path to $M + N - 1$ (`1,023` steps), unlocking **`256.25x`** theoretical parallelism (`> N / 2` formally proved in `wavefront_square_speedup_exceeds_half_N`).
