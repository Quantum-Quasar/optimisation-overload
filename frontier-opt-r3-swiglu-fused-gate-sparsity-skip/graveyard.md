# Falsification Graveyard — `SwiGLU Gate-First Early-Exit`

Documented naive FFN execution and pruning designs tested and rejected due to wasted FLOPs, memory-gather overhead, or SiLU-trough accuracy collapse.

---

## 1. `[NOT PROMISING]` Fused Dense `[W_g, W_u]` Projection Before Sparsity Check
- **Design:** Standard inference engines fuse `W_g` and `W_u` into one `[d, 2 * d_ff]` GEMM (`2 * d * d_ff` MACs) and only apply sparsity to `W_down`.
- **Theoretical Failure:** Computing `u = x W_u` densely before inspecting `a = act(x W_g)` wastes `100%` of `W_u` MACs on dead neurons (`0 * u_j = 0`). Even at `90%` sparsity, fused `[W_g, W_u]` pays `(2 + 0.1)/3 = 70.0%` of dense FLOPs (`1.43×` max) instead of gate-first's `(1 + 0.2)/3 = 40.0%` (`2.50×`), forfeiting half of the asymptotic `2/3` FLOP savings (`swiglu_two_thirds_asymptotic_floor`).
- **Breaks at:** Any sparsity `s >= 50%`, where decoupling `W_g` first unlocks both `W_u` column skipping and `W_down` row skipping.

## 2. `[NOT PROMISING]` Pruning SwiGLU When Gate Pre-Activations Sit in the SiLU Negative Trough (`g ~ N(-1.2, 1.0)`)
- **Design:** Apply magnitude thresholding `|silu(g_j)| <= tau` to an uncalibrated / unit-variance gate distribution centered at `-1.2` (right on top of SiLU's global minimum `silu(-1.278) = -0.2785`).
- **Observed Quantitative Failure (`sim.py` ablation, `gate_gain=1.0, bias_g=-1.2`):**
  - Because `|silu(g)|` piles up near `0.25–0.278`, even `25%` sparsity requires `tau = 0.1832` and incurs **`23.17%` RelRMSE** (`46.25%` RelRMSE at `50%` sparsity) — compared to **`0.62%` RelRMSE** at `25%` sparsity (`3.59%` at `50%`) on heavy-tailed trained-LLM gate activations (`gate_gain=3.5, bias_g=-2.5`).
- **Breaks at:** Models without negative-tail gate separation; requires either ReGLU/Relu² exact zeros or heavy-tailed trained SwiGLU gates.

## 3. `[NOT PROMISING]` Over-Aggressive SwiGLU Threshold Beyond the SiLU Trough (`tau > 0.28`)
- **Design:** Push SwiGLU thresholded sparsity to `90%` (`tau = 1.6554`), exceeding the SiLU negative trough `0.2785` and pruning actively firing positive neurons.
- **Observed Quantitative Failure (`sim.py`):**
  - RelRMSE jumps from `0.0359` (`s = 50%, tau = 0.1434`) and `0.0791` (`s = 70%, tau = 0.2556`) to **`0.2635` (`26.35%` error)** at `s = 90%`, while the L2 bound blows up `20×` (`3053.6` vs `147.8`).
- **Breaks at:** `tau > 0.28` (where positive active neurons begin getting pruned).

## 4. `[NOT PROMISING]` Unfused NumPy Fancy-Index Gather at Low Sparsity (`s <= 50%`)
- **Design:** Allocate new temporary submatrices via `W_u_T[active]` and `W_down[active]` in Python/NumPy when `active` contains `>= 50%` of `d_ff` rows.
- **Observed Quantitative Failure (`sim.py`, `d=1024, d_ff=4096`):**
  - At `s = 0%..50%`, the memory-allocation + gather copy cost makes `gate_first_sparse_ffn` `0.26×..0.55×` slower than contiguous BLAS GEMM despite `1.00×..1.50×` fewer FLOPs.
  - Real wall-clock speedup crosses `> 1.0×` at `s >= 70%` (`1.41×` at `70%`, **`2.79×`** at `90%` for ReGLU; **`2.55×`** at `90%` for SwiGLU).
- **Breaks at:** `s < 70%` without a fused indexed-GEMM / gather-on-the-fly GPU kernel (e.g., Triton/CUTLASS).
