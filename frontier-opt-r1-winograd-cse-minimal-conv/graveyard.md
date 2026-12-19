# Graveyard: Rejected & Failed Designs

Quantitative record of naive or over-aggressive Winograd designs that failed accuracy or performance criteria.

## 1. High-Order Integer-Point `F(6×6, 3×3)` in FP16 (`[NOT PROMISING]`)
- **Idea:** Push Cook-Toom tile size to $m = 6$ using integer interpolation points $\{0, \pm 1, \pm 2, \pm 3, \infty\}$ to achieve a $5.0625\times$ multiplication reduction ($64$ vs $324$ mults per tile).
- **Failure Mode:** Vandermonde matrix conditioning grows exponentially with maximum interpolation node magnitude: $\kappa_2(B^T) = 429.51$, $\kappa_2(G) = 26.23$, $\kappa_2(A^T) = 405.64$. While exact in FP64 (`Rel L2 = 1.92e-13`), in FP16 the 2D amplification causes catastrophic cancellation with **`Rel L2 = 7.39e-01` (73.9% relative error)** — completely unusable for half-precision inference.
- **Mitigation:** Use `F(4×4, 3×3)` ($\kappa_2(B^T) = 20.07$, FP16 `Rel L2 = 3.88e-03`) or `F(2×2, 3×3)` ($\kappa_2(B^T) = 2.41$, FP16 `Rel L2 = 8.29e-04`); if $m=6$ is strictly required in FP32, replace $\pm 3$ with fractional nodes $\pm \tfrac{1}{2}$ (drops $\kappa_2(B^T)$ from `429.51` to `30.95` and FP16 error from `73.9%` to `0.75%`).

## 2. Unfactored Dense Matrix-Multiply Transforms (`[NOT PROMISING]`)
- **Idea:** Compute $B^T d B$ and $A^T M A$ via generic `np.tensordot` / dense $6 \times 6$ matrix multiplication instead of algebraic Common Subexpression Elimination (CSE).
- **Failure Mode:** Performs `360` additions (plus `432` scalar multiplications) per 2D tile for $B^T d B$ instead of `144` CSE additions and `0` general multiplications — **$2.5\times$ more additions (`+150%` waste)** than CSE and **`1.55×` slower end-to-end** (`84.08 ms` vs `54.22 ms` at $C=512$, `16×16`).

## 3. Winograd on Low-Channel / Depthwise Layers (`[NOT PROMISING]`)
- **Idea:** Apply `F(4×4, 3×3)` unconditionally to all `3×3` convolutions, including early stem layers ($C_{\text{in}} \le 32$) or depthwise separable convolutions ($C_{\text{group}} = 1$).
- **Failure Mode:** Transform cost scales as $O((C_{\text{in}} + C_{\text{out}}) P)$ while Winograd-domain GEMM scales as $O(C_{\text{in}} C_{\text{out}} P)$. When $C \le 32$ (or depthwise), the $O(C)$ transform overhead dominates the $O(C^2)$ multiply savings, yielding net wall-clock slowdowns (`0.42×–0.74×` vs direct im2col+GEMM in NumPy). Winograd is strictly profitable once $C_{\text{in}}, C_{\text{out}}$ are large enough for GEMM to dominate (e.g., $C \ge 256$).

## 4. Strided 6D Tile Materialization with Non-Contiguous Axis-1 Writes (`[NOT PROMISING]`)
- **Idea:** Extract `(N, C, n_th, n_tw, 6, 6)` via `as_strided`, materialize a transposed 4D buffer `(6, 6, C, P)`, and run `t[:, j]` strided slices for the horizontal transform pass.
- **Failure Mode:** Each `t[:, j]` slice strides across `6 * C * P` elements, destroying L1/L2 cache locality and allocating ~30 strided temporary buffers (`BT` alone took `48.5 ms` vs `8.5 ms` for the actual BLAS GEMM at $C=256$). Replacing strided indexing with cache-contiguous `(C, P)` list-based CSE passes cut transform latency sharply and unlocked real end-to-end wins over dense transforms.
