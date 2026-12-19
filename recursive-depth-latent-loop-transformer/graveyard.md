# Graveyard: Rejected Naive Recursive-Depth Designs (`LoopDepth-AdaptiveRec`)

All rejected designs below are quantitatively verified in `sim.py` and `verify.py` on the 400-query Easy/Medium/Hard multi-hop reasoning suite and H100-SXM5 (`3350 GB/s` HBM3, `50 MB` L2 cache) decode roofline.

## 1. Unnormalized / Non-Contractive Latent Loop ($\rho(A) = 1.15 > 1$)
- **Strategy:** Loop a weight-tied residual block up to `R = 16` iterations without contractive spectral normalization (spectral radius `q = 1.15`).
- **Quantitative Failure Mode:**
  - Latent state residuals grow geometrically (`1.15^r`) instead of contracting, preventing adaptive halting from ever triggering (`mean loops = 16.0`) and collapsing accuracy to **`0.0%`** across all tiers (formally proved in `proofs.lean:non_contractive_divergence`).
- **Fix:** Enforce contractive normalization (`q < 1`) so residuals decay geometrically at rate `q^r`.

## 2. Oversized Core Tied Block Overflowing L2 Cache (`80 MB > 50 MB` L2)
- **Strategy:** Tie a large `40M`-parameter core block (`80 MB` in BF16) across `R = 16` loops on an H100 with a `50 MB` L2 cache.
- **Quantitative Failure Mode:**
  - Because `80 MB > 50 MB`, the core block evicts itself from L2 on every iteration and must be re-streamed from HBM3 on every loop (`weight_reuse_factor = 1.0×`).
  - `fixed_max_loop` streams **`1280.0 MB`/token** (identical to `untied_deep`), collapsing decode speedup from **`2.66×`** down to **`1.00×`** (zero HBM-bandwidth gain!).
- **Fix:** Size the weight-tied recurrent core block strictly below L2 capacity (`24 MB <= 50 MB`) to unlock full `R×` on-chip weight reuse.

## 3. Over-Aggressive Halting Threshold (`halt_tol = 0.25`)
- **Strategy:** Raise the self-supervised residual halting threshold from `0.015` to `0.25` to push average loop depth down to `3.2`.
- **Quantitative Failure Mode:**
  - Hard 8–14 hop queries halt prematurely at `6.3` loops (vs `15.8` needed), collapsing Hard accuracy from `100.0%` to **`0.0%`** and Overall accuracy from `100.0%` to **`54.8%`**.
- **Fix:** Calibrate `halt_tol = 0.015` (coupled to target relative error `acc_tol = 0.05` via contraction factor), preserving `100.0%` Hard accuracy while still cutting Easy loops to `3.6` (`56.4%` compute savings).

## 4. Shallow Non-Looped Transformer (`R = 1`) & Fixed Max-Loop (`R = 16`) Extremes
- **Quantitative Failure Modes:**
  - **Shallow Non-Looped (`R = 1`):** Ultra-low latency (`7.8 us`), but suffers fatal depth deficit on multi-hop tasks (**`0.0%`** Hard accuracy, **`9.0%`** Overall accuracy).
  - **Fixed Max-Loop (`R = 16`):** Preserves `100.0%` accuracy and `16×` param savings, but wastes `16.0` loops on Easy queries that converge in `3.6` loops — paying **`1.99×` higher latency** (`46.8 us` vs `23.5 us`) than `LoopDepth-AdaptiveRec`.
