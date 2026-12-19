# Graveyard: Rejected Naive Fusion Designs (`FuseBound-ElemOps`)

All rejected designs below are quantitatively verified in `sim.py` and `verify.py` on an H100-SXM5 roofline (`3350 GB/s` HBM3, `65536` regs/SM, `R_max = 64` regs/thread at 1024 active threads/SM, `BF16` activations, `T = 2048` tokens).

## 1. Monolithic Over-Fused All-in-One Kernel (`Add+RMSNorm+RoPE+SwiGLU` Exceeding `R_max = 64`)
- **Strategy:** Force all elementwise ops and wide hidden-dimension buffers into a single kernel (`6` base tensor passes, `1` launch) without respecting the per-thread register cap `R_max = 64`.
- **Quantitative Failure Mode:**
  - At `D = 4096` (`76` regs/thread, `12` spills, `0.84` occ): local-memory spill traffic inflates total HBM traffic to `200.1 MB` (`66.2 us`, `1.57×`), already slower than `partial_fusion` (`64.6 us`, `1.61×`) and `FuseBound-ElemOps` (`48.1 us`, `2.17×`).
  - At **`D = 8192`** (`96` regs/thread, `32` spills, `0.67` occ): **exact spill-penalty crossover** — total HBM traffic explodes to **`989.5 MB`** (vs `436.2 MB` unfused), dropping speedup to **`0.56×`** (`1.78×` slowdown vs unfused eager!).
  - At **`D = 16384`** (`136` regs/thread, `72` spills, `0.47` occ): total HBM traffic hits **`5234.5 MB`** (`1945.5 us`, **`0.15×`** — `6.50×` slower than unfused eager and `12.70×` slower than `FuseBound-ElemOps`).
- **Fix:** Partition fusion at register-budgeted boundaries (`R <= R_max = 64`): 2 kernels (`Add+RMSNorm+RoPE` + `SwiGLU`) with `0` spills and `1.00` occupancy.

## 2. Unfused PyTorch Eager Elementwise Chain (`6` Kernels, `13` Tensor Passes)
- **Strategy:** Execute `ResidualAdd`, `RMSNorm`, `RoPE`, `SiLU`, and `Mul` as separate eager ops.
- **Quantitative Failure Mode:**
  - Materializes `3` unnecessary intermediate full-tensor round-trips (`6` wasted HBM passes = `46.2%` of total memory traffic: `218.1 MB` vs `117.4 MB` at `D = 4096`, `872.4 MB` vs `469.8 MB` at `D = 16384`).
  - Pays `6 × 6.5 us = 39.0 us` kernel launch overhead, which dominates small-batch decode (`T = 64, D = 4096`: `39.0 us` launch vs `2.0 us` HBM time, leaving `>2.5×` speedup on the table).

## 3. Partial Fusion Only (`Add+RMSNorm` + Separate `RoPE` + `SwiGLU`, `9` Tensor Passes)
- **Strategy:** Fuse only `Add+RMSNorm` and `SwiGLU` while leaving `RoPE` as a separate kernel.
- **Quantitative Failure Mode:**
  - Still writes and re-reads the full normalized activation tensor `z` between `RMSNorm` and `RoPE` (`2` extra HBM passes = `+28.6%` unnecessary HBM traffic: `151.0 MB` vs `117.4 MB` at `D = 4096`, `604.0 MB` vs `469.8 MB` at `D = 16384`).
  - Leaves `1.30×–1.34×` wall-clock latency uncaptured relative to `FuseBound-ElemOps` (`64.6 us` vs `48.1 us` at `4K`; `199.8 us` vs `153.2 us` at `16K`).

## 4. Naive FP16 Variance Accumulation Inside Fused RMSNorm
- **Strategy:** Accumulate `sum(h^2)` in `FP16` instead of `FP32` registers to halve register count inside a fused RMSNorm+RoPE kernel.
- **Quantitative Failure Mode:**
  - On any activation outlier `|h| >= 256` (e.g., `300.0`, common in transformer residual streams), `h^2 = 90000 > FP16_MAX (65504)` immediately overflows to **`Inf` / `NaN`** (verified in `sim.py:run_numerical_parity_check`), corrupting the entire token representation.
  - **Fix:** Always accumulate RMSNorm variance in `FP32` registers while storing activations in `BF16` (`<1e-13` FP64 reference parity).
