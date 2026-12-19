# Graveyard — Rejected & Failed Mamba-2 SSD Implementations

Every entry below was tested directly in `sim.py` (`N = 64, P = 64`, FP64/FP32, `seed = 42`) and formally bounded in `proofs.lean`.

## 1. `[NOT PROMISING]` Naive Sequential $O(T)$ Scalar-Decay Recurrence
- **Idea:** Compute $h_t = a_t h_{t-1} + B_t x_t^\top$, $y_t = C_t^\top h_t$ step-by-step in a loop over $t = 0, \dots, T-1$.
- **Why it fails:** Every token step must load and store the full $N \times P$ recurrent state matrix in HBM for only $4 N P$ FLOPs, pinning arithmetic intensity to **0.97 FLOP/byte** (less than 0.4% of an H100 Tensor-Core roofline of ~295 FLOP/byte). Because $h_t$ depends serially on $h_{t-1}$, BLAS3 matrix-matrix units sit completely idle.
- **`breaks_at`:** Breaks at **any sequence length $T \ge 64$** on modern accelerators; on CPU (`T = 2048`), wall-clock time is **18.92 ms** vs **5.03 ms** for Chunkwise SSD (`3.8×` slower) and **44.0× lower arithmetic intensity** (`0.97` vs `42.7 FLOP/B`). Formally bounded by `ssd_arithmetic_intensity_dominance` in `proofs.lean`.

## 2. `[NOT PROMISING]` Naive $O(T^2)$ Materialized Semiseparable Matrix ($M = L \circ (C B^\top)$)
- **Idea:** Exploit the dual quadratic form directly by materializing the full $T \times T$ lower-triangular decay matrix $L$ and attention-like score matrix $M = L \circ (C B^\top)$, then multiplying $Y = M X$.
- **Why it fails:** Materializing $L$ and $M$ requires $O(T^2)$ HBM memory and $2 T^2 (N + P)$ FLOPs, reproducing the exact quadratic bottleneck of standard Transformers while discarding the rank-$N$ off-diagonal structure of 1-semiseparable matrices.
- **`breaks_at`:** Breaks past **$T > Q + 2N = 192$** (formally proved in `ssd_flop_dominance_over_quadratic`). At `T = 2048`, FLOPs are **16.0× higher** than Chunkwise SSD (`Q = 64`), and CPU wall-clock time explodes to **208.35 ms** (`41.4×` slower than Chunkwise SSD's `5.03 ms`).

## 3. `[NOT PROMISING]` Prefix-Sum Subtraction `segsum_unstable` (`cs[i] - cs[j]`)
- **Idea:** Compute lower-triangular log-decay segment sums via a single cumulative sum `cs = cumsum(log_a)` followed by pairwise subtraction `cs[:, None] - cs[None, :]` (documented as `segsum_unstable` in `state-spaces/mamba/mamba_ssm/modules/ssd_minimal.py`).
- **Why it fails:** Under deep negative log-decays (e.g., $\log a_t \in [-6.0, -2.5]$ over $T = 512$, where prefix sums reach $\approx -2{,}200$), subtracting two large negative FP32 numbers causes catastrophic floating-point cancellation in the mantissa (and `NaN` when combined with $-\infty$ masks or `exp(cs_i) / exp(cs_j)` underflow).
- **`breaks_at`:** Breaks in **FP32 at $T = 512$** with steep decays: `segsum_unstable` incurs **`4.29e-06` max error** vs **`1.41e-08`** for `segsum_stable` (**`304×` worse cancellation error**).

## 4. `[NOT PROMISING]` Extreme Chunk Sizes ($Q = 1$ Degenerate Collapse & $Q \ge 256$ Quadratic Blowup)
- **Idea:** Pick an arbitrary chunk size $Q$ without balancing intra-chunk $O(T Q)$ GEMM work against inter-chunk $O((T/Q)^2)$ boundary passing.
- **Why it fails:**
  - **$Q = 1$ (too small):** Collapses to $C = T$ chunks, turning Step 3's inter-chunk scan into a full $(T+1)\times(T+1)$ quadratic pass over $(N, P)$ states and collapsing arithmetic intensity to **1.0 FLOP/byte**.
  - **$Q \ge 256$ (too large):** Intra-chunk Step 1 (`Y_diag`) dominates with $O(T Q)$ quadratic work and overflows fast on-chip SRAM tiles.
- **`breaks_at`:** Measured at `T = 1024, N = 64, P = 64`:
  - `Q = 1`: **1866.90 ms** (`868×` slower than `Q* = 64` at `2.15 ms`), `AI = 1.0 FLOP/B`.
  - `Q = 256`: **7.10 ms** (`3.3×` slower than `Q* = 64`).
  - `Q = 512`: **15.95 ms** (`7.4×` slower than `Q* = 64`).
  Formally captured by `chunk_size_extremes_graveyard` in `proofs.lean`.
