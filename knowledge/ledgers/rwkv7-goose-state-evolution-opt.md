# Ledger: Hardware-Fused RWKV-7 ("Goose") Generalized Delta-Rule State Evolution Kernels
- **Directory:** `rwkv7-goose-state-evolution-opt/`
- **Audit Section(s):** Wave 45 — RWKV-7 ("Goose") Generalized Delta-Rule State Evolution Kernels
- **Verification Contract:** `python3 rwkv7-goose-state-evolution-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 45 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `ChunkedWYGeneralizedDeltaScan`** | `[PROMISING]` | **2.22e-16** state / **3.89e-16** output parity, **3.17e-6** overwrite MSE, **16.75x** HBM traffic ↓, **9.0** FLOPs/B AI | Exact FP64 parity (`<1e-12`) | Division-free unit-lower-triangular $C \times C$ WY solve + BLAS3 GEMMs; immune to $w_t \to 10^{-6}$ underflow |
| **Algo 2: `FusedSRAMRegisterO1Decode`** | `[PROMISING]` | **1.67e-16** state / **2.22e-16** output parity, exact **512 B** $O(1)$ decode state, **3.53x** HBM traffic ↓ vs F3 | Exact FP64 parity (`<1e-12`) | Single-pass row-fused SRAM/register state update eliminates KV-cache growth ($O(1)$ wrt $T$) |
| **F1: `DiagonalDecayOnlyAblation`** | `[NOT PROMISING]` | **0.099891** overwrite MSE (**31,509x** worse than RWKV-7), **1.9491** output error | Structural expressivity gap | Without $-\hat{\kappa}_t (a_t \odot \hat{\kappa}_t)^\top$, stale key values persist under $w_t = 0.96$ and corrupt overwrites |
| **F2: `UnnormalizedKappaExplosion`** | `[NOT PROMISING]` | **9630.88** state Frobenius norm (`numerically_stable = False`), **3534.03** output error | Spectral instability | Unnormalized $\|\kappa\|_2 = 2.2 > \sqrt{2}$ pushes eigenvalue $|1 - a\|\kappa\|^2| > 1$, causing exponential blowup |
| **F3: `UnfusedGlobalHBMStateSpill`** | `[NOT PROMISING]` | **0.5373** FLOPs/B AI, **548,864 B** HBM traffic (**16.75x** Algo 1) | Exact but HBM-bound | Four separate unfused HBM reads/writes of $S_t$ per token saturate HBM bandwidth |

## Reusable Verified Primitives (For Other Problems)
- **`DivisionFreeChunkedWYDeltaScan`**: Exact chunk-wise WY formulation for generalized diagonal + rank-1 delta-rule recurrences using strictly multiplicative decay products (zero divisions, `2.22e-16` parity). Lives in `rwkv7-goose-state-evolution-opt/simulator.py` (`algo1_chunked_wy_parallel_scan`) and `proofs.lean` (`unit_lower_triangular_diagonal_invertible`, `chunked_wy_sequential_depth_reduction`).
- **`SinglePassO1StateDecode`**: Register/SRAM-resident row-fused matrix state update guaranteeing $O(d^2)$ sequence-length-independent decode memory (`1.67e-16` parity). Lives in `simulator.py` (`algo2_fused_sram_o1_decode`) and `proofs.lean` (`o1_decode_footprint_independent_of_T`, `fused_decode_4x_hbm_savings`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** F1 — Simplifying RWKV-7 to diagonal-only decay ($S_t = S_{t-1}\operatorname{diag}(w_t) + v_t k_t^\top$, RWKV-6 style) to avoid the rank-1 WY solve.
  - **`breaks_at`:** Any associative key-overwrite workload: overwrite recall MSE jumps `31,509x` from `3.17e-6` to `0.099891` because old key projections cannot be selectively zeroed.
  - **`salvage`:** Pure diagonal decay suffices for non-overwriting running averages or short-window exponential smoothing.
  - **`closeness`:** Only matches RWKV-7 when keys are mutually orthogonal and never overwritten within the decay horizon $1/(1-w)$.
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — Omitting L2 normalization on removal keys $\kappa_t$ to save a vector norm reduction per step.
  - **`breaks_at`:** $\|\kappa_t\|_2 > \sqrt{2}$ (`2.2` in test): Householder/delta eigenvalue $1 - a\|\kappa\|^2$ exits $[-1, 1]$, exploding state norm to `9630.88` (`3,765x`).
  - **`salvage`:** Fusing L2 normalization of $\hat{\kappa}_t$ into the preceding linear projection epilogue adds negligible $<1\%$ latency.
  - **`closeness`:** Only stable if weights are strictly constrained so $\|\kappa_t\|_2 \le 1$ everywhere.
- **`kind`:** `hardware_wall`
  - **`strategy`:** F3 — Implementing RWKV-7 as 4 unfused PyTorch/CUDA ops (decay, matvec removal, outer-product write, receptance readout).
  - **`breaks_at`:** HBM traffic inflates to `548,864 B` (`16.75x` Algo 1, `3.53x` Algo 2) with `0.5373` FLOPs/B arithmetic intensity.
  - **`salvage`:** Useful solely as an exact golden reference for unit testing fused kernels.
  - **`closeness`:** Never competitive on GPU hardware; fusion is mandatory for both prefill (`Algo 1`) and decode (`Algo 2`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `ChunkedWYGeneralizedDeltaScan` with an associative inter-chunk binary-tree scan for multi-GPU context parallelism across $T = 1\text{M}$ tokens.
- [ ] Quantize persistent decode state $S_t$ to FP8 E4M3 with per-row scaling factors while keeping the rank-1 removal dot product in FP32.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 45 (RWKV-7 Goose Delta-Rule):** `[Empirical Note — Promising]` `ChunkedWYGeneralizedDeltaScan` (`2.22e-16` parity, `16.75x` HBM reduction, `9.0` FLOPs/B AI) and `FusedSRAMRegisterO1Decode` (`1.67e-16` parity, exact `512 B` $O(1)$ decode state) outperform diagonal-only decay (`F1`, `31,509x` worse overwrite MSE), unnormalized $\kappa$ (`F2`, `9630.9` norm blowup), and unfused 4-pass kernels (`F3`, `0.54` FLOPs/B AI) (`rwkv7-goose-state-evolution-opt/`, 10 Lean 4.36.0 theorems).
