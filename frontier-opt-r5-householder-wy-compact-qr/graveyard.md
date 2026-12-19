# Falsification Graveyard — `Schreiber-Van Loan Compact WY Blocked QR`

Documented naive QR factorization and blocking strategies tested and rejected due to memory-bandwidth starvation, loss of orthogonality, or suboptimal panel/storage scaling.

---

## 1. `[NOT PROMISING]` Unblocked BLAS-2 Householder QR (`unblocked_householder_qr`)
- **Design:** Apply each Householder reflector $H_k = I - \beta_k v_k v_k^\top$ sequentially to the trailing submatrix via BLAS-2 `GEMV + GER`.
- **Theoretical Failure:** Streams the trailing matrix $A_{k:, k:}$ across memory $b$ separate times for every $b$ columns (`2 * b * m * n` elements), capping arithmetic intensity at `0.250 FLOP/byte` in FP64 (`blas3_strict_memory_traffic_reduction`, `blas3_arithmetic_intensity_boost`).
- **Observed Quantitative Failure (`sim.py`, `N = 512`):**
  - `0.0%` BLAS-3 FLOPs; takes **`385.95 ms`** vs **`44.69 ms`** (`b = 32`, **`8.64×` slower**) and **`40.81 ms`** (`b = 64`, **`9.46×` slower**) for Compact WY Blocked QR.
- **Breaks at:** Any matrix `N >= 128`, where HBM/DRAM memory bandwidth bottlenecks BLAS-2 outer products.

## 2. `[NOT PROMISING]` Oversized Panel Block Size (`b >= N / 4`)
- **Design:** Increase panel block size `b` aggressively (e.g., `b = 64` or `b = 128` on `N = 512`) hoping for even higher BLAS-3 arithmetic intensity.
- **Theoretical Failure:** Panel factorization is inherently BLAS-2 ($O(m b^2)$) and the triangular $T$ build costs $O(m b^2 + b^3)$. Growing `b` too large shifts FLOPs *back* from BLAS-3 into the BLAS-2 panel and increases panel traffic.
- **Observed Quantitative Failure (`sim.py`, `N = 512`):**
  - Moving from `b = 32` to `b = 64` drops BLAS-3 FLOP fraction from **`93.34%` down to `87.43%`** and reduces trailing memory-traffic reduction from **`10.27×` down to `8.09×`** (AI boost drops from **`11.17×` to `9.46×`**).
- **Breaks at:** `b / N > 0.125`, where BLAS-2 panel overhead erodes the BLAS-3 advantage.

## 3. `[NOT PROMISING]` Original Non-Compact Bischof-Van Loan WY (`Q = I + W Y^T`)
- **Design:** Store two full $m \times b$ factor matrices $W$ and $Y$ (`2 * m * b` floats) instead of Schreiber-Van Loan's $m \times b$ unit-lower-trapezoidal $Y$ plus tiny $b \times b$ upper-triangular $T$.
- **Theoretical Failure:** Requires nearly `2×` the scratchpad/register storage (`m*b + b*b < 2*m*b` for all `b < m`, proved in `compact_wy_storage_beats_original_wy`) and incurs extra $O(m b^2)$ matrix-vector traffic forming $W$ explicitly when $Y$ can be stored in-place below the diagonal of $R$.
- **Breaks at:** Tall-skinny matrices (`m >> b`) and SRAM-constrained GPU Tensor-Core tiles.

## 4. `[NOT PROMISING]` Classical Gram-Schmidt (CGS) for BLAS-3 QR on Ill-Conditioned Matrices
- **Design:** Attempt to get BLAS-3 speed via Classical Gram-Schmidt ($Q^\top A$) instead of Householder Compact WY.
- **Theoretical Failure:** Unlike Householder reflectors (which are unconditionally orthogonal to machine precision $O(\varepsilon_{\text{mach}})$ regardless of $\kappa(A)$), CGS suffers catastrophic loss of orthogonality proportional to $\varepsilon_{\text{mach}} \kappa(A)^2$, losing all orthogonality once $\kappa(A) \ge 10^8$ — whereas Compact WY QR maintains `||Q^T Q - I|| < 1e-12` even at $\kappa(A) = 10^{10}$ (verified in `test_ill_conditioned_matrix_preserves_orthogonality`).
- **Breaks at:** Any matrix with condition number $\kappa(A) \ge 10^6$.
