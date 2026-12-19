# Graveyard: Failed & Rejected Designs (`test-time-training-ttt-linear-hidden`)

Every rejected design below is paired with its exact quantitative `breaks_at` threshold verified by `sim.py` and `verify.py`.

## 1. Token-by-Token Sequential TTT-Linear (`b = 1`)
- **Kind:** `hardware_wall`
- **Strategy:** Update `W_t` via rank-1 outer product after every single token (`b = 1`) without dual-form chunk parallelization.
- **Breaks At:** H100 Tensor Core roofline (`d = 128, H = 32, L = 65,536`): `b = 1` reduces every step to a memory-bound GEMV with arithmetic intensity **`1.5 FLOP/byte`** and **`3%` Tensor Core utilization**, requiring **`210.37 ms`** (`311.5K tok/s`) vs **`3.99 ms`** (`16.4M tok/s`) at `b = 64` (**`52.70×` slower**; `chunk_state_io_reduction_exact` in `proofs.lean`).
- **Salvage:** Strictly optimal for online tracking MSE (`0.00000` stale-gradient lag) and unavoidable during `batch = 1` single-token autoregressive decode.

## 2. Naive Oversized Constant Inner-Loop Learning Rate (`eta * L > 2.0`)
- **Kind:** `counterexample`
- **Strategy:** Use a fixed aggressive inner-loop step size `eta` without normalizing by the chunk key Gram spectrum `L = lambda_max(K K^T)` (or its trace upper bound `tr(K K^T)`).
- **Breaks At:** Exact spectral threshold **`eta * L > 2.0`** (`oversized_inner_lr_instability` in `proofs.lean`). On anisotropic keys (`b = 32, d = 32, 2048 tokens`), crossing from `eta * L = 1.90` (`MSE = 0.00043`, `max||W|| = 5.39`) to **`eta * L = 2.05`** triggers an immediate **`20.7×` MSE spike** (`0.00892`), and **`eta * L >= 2.50`** causes catastrophic exponential divergence (`max||W|| > 1.16e+06`, `MSE = inf`).
- **Salvage:** Per-chunk spectral normalization (`TTTChunk-StableOpt`, `eta_t = 0.90 / lambda_max(H_t)`) or trace normalization (`trace_upper_bound_ensures_contraction` in `proofs.lean`) guarantees strict contraction `|1 - eta * L| < 1` on every chunk.

## 3. Primal Mini-Batch Materialization (`b = 16..64` Without Dual Form)
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Compute mini-batch TTT-Linear by explicitly materializing all `b` intermediate weight matrices `W_1..W_b in R^{d x d}` per head in HBM/SMEM instead of using the dual-form Gram matrix `triu(K^T Q)`.
- **Breaks At:** Any chunk size `b >= 16` with `d = 128` (`dual_workspace_strictly_below_primal` in `proofs.lean`): primal materializes `b * d^2` elements (`64 * 16,384 = 1,048,576` floats/head = `64 MB` across 32 heads in BF16), whereas dual form materializes only `b^2 = 4,096` Gram entries/head (**`256×` smaller workspace** at `b = 64, d = 128`) with identical output (`<= 3.33e-16` FP64 difference).
- **Salvage:** Primal form is only needed when `b = 1` (single-token decode).

## 4. Over-Chunked Dual Form (`b >= 256` / `b = 512`)
- **Kind:** `regime_inversion`
- **Strategy:** Push chunk size `b` far beyond head dimension `d = 128` (`b = 256..512`) to chase maximum arithmetic intensity.
- **Breaks At:** Two simultaneous walls at `b > d = 128`:
  1. **Stale-Gradient Adaptation Loss:** Because all gradients in a chunk are evaluated at the stale chunk-start state `W_0`, online drifting-target reconstruction MSE degrades **`5.8×`** at `b = 256` (`0.00186`) and **`12.1×`** at `b = 512` (`0.00386`) relative to `b = 64` (`0.00032`) — and **`30×`** relative to `b = 32` (`0.00013`).
  2. **Quadratic Gram FLOP Wall:** Formalized in `oversized_chunk_quadratic_gram_wall` (`proofs.lean`), for `b > d` the `O(b^2 d)` Gram matrix dominates the `O(b d^2)` linear projections (`4 b^2 d > 6 b d^2` once `b > 1.5 d = 192`).
- **Salvage:** Restricting dual-form chunk size to **`b in [16, 64]`** captures `15.2×–52.7×` speedup and `100%` Tensor Core utilization while keeping online MSE low and Gram workspace tiny.
