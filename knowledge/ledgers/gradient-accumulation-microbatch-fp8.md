# Ledger: Exact Stochastic-Rounding FP8/BF16 Microbatch Gradient Accumulation
- **Directory:** `gradient-accumulation-microbatch-fp8/`
- **Audit Section(s):** Wave 58 — Preventing Microbatch Underflow Stall in 100T-Token Training
- **Verification Contract:** `python3 gradient-accumulation-microbatch-fp8/verify.py` (`PASS`)
- **Last Updated:** Wave 58 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `StochRound-BF16-TreeAccum`** | `[PROMISING]` | **`0.003013`** rel L2 error & **`0.000063`** bias at $K=4096$ (**`290x`** lower than F1), **`2.0x`** HBM savings (`2.0 B/param`), `5.0e-7` descent loss | Exact BF16 bit model + Lean 4 (`sr_exact_unbiased_expectation`, `tree_depth_lt_sequential`) | $\log_2 K$ tree depth keeps operand scales matched; unbiased SR eliminates drift |
| **Algo 2: `Compensated-FP8-Kahan-SR`** | `[PROMISING]` | **`0.033295`** rel L2 error & **`0.000199`** bias at $K=4096$ (**`29.8x`** lower than F2), **`1.94x`** HBM savings (`2.0625 B/param`), `5.2e-7` descent loss | Exact FP8-E4M3 model + Lean 4 (`kahan_residual_conservation`) | Two-level $\sqrt{K}$-chunked FP8 carry captures rounding residuals before flushing to main FP8 accumulator |
| **F1: `Sequential-BF16-RTNE`** | `[NOT PROMISING]` | **`0.873749`** rel L2 error & **`0.866567`** bias at $K=4096$ (`290x` worse than Algo 1); `26.5x` worse descent loss at $K=1024$ | Exact BF16 RTNE + Lean 4 (`bf16_rtne_swamping_threshold`) | Swamping wall hits at $K > 256$ once $|g_k| < \frac{1}{2}\text{ULP}(A)$ |
| **F2: `Sequential-FP8-RTNE`** | `[NOT PROMISING]` | **`0.990664`** rel L2 error at $K=4096$ (`329x` worse than Algo 1); **`0.345458`** completely stalled descent loss at $K=1024$ | Exact FP8 RTNE + Lean 4 (`fp8_rtne_swamping_threshold`) | Swamping wall hits immediately at $K \ge 16$ (3-bit mantissa) |
| **F3: `Sequential-FP8-SR-Unscaled`** | `[NOT PROMISING]` | **`0.173224`** rel L2 error at $K=4096$ (`57.5x` worse than Algo 1, `5.2x` worse than Algo 2) | Exact FP8 SR | Uncompensated sequential SR accumulates $O(K \cdot \text{ULP}^2)$ variance across $K$ steps |

## Reusable Verified Primitives (For Other Problems)
- **`PairwiseTreeBF16SR`**: Unbiased $O(\log K)$-depth BF16 stochastic-rounding reducer with 2.0 B/param footprint (`gradient-accumulation-microbatch-fp8/simulator.py:accumulate_microbatches`, proved in `proofs.lean:sr_exact_unbiased_expectation`, `sr_variance_quarter_bound`, `tree_depth_lt_sequential`).
- **`TwoLevelChunkedFP8Kahan`**: Pure FP8-E4M3 accumulator with $\sqrt{K}$-chunked high-resolution FP8 Kahan residual carry (`simulator.py:accumulate_microbatches`, proved in `proofs.lean:kahan_residual_conservation`, `kahan_fp8_saves_19x_tenth`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** F1 — `Sequential-BF16-RTNE`: accumulate microbatch gradients sequentially into a BF16 buffer with round-to-nearest-even.
  - **`breaks_at`:** Microbatch count $K \ge 256$ (`0.055` error at $K=256$, `0.552` at $K=1024$, `0.874` at $K=4096$) because BF16 has only 7 mantissa bits ($2^{p+1}=256$).
  - **`salvage`:** BF16 2-byte storage layout works cleanly once paired with pairwise tree reduction + stochastic rounding (Algo 1).
  - **`closeness`:** Only viable for small microbatch counts $K \le 32$.
- **`kind`:** `hardware_wall`
  - **`strategy`:** F2 — `Sequential-FP8-RTNE`: accumulate microbatch gradients sequentially in FP8-E4M3 with RTNE.
  - **`breaks_at`:** Microbatch count $K \ge 16$ (`0.494` error already at $K=64$, `0.991` at $K=4096$, complete descent stall `0.345` loss at $K=1024$).
  - **`salvage`:** FP8-E4M3 format is reusable when augmented with a second FP8 Kahan carry buffer and $\sqrt{K}$-chunked stochastic rounding (Algo 2).
  - **`closeness`:** Only viable for $K \le 4$ microbatches.
- **`kind`:** `false_step`
  - **`strategy`:** F3 — `Sequential-FP8-SR-Unscaled`: add stochastic rounding to sequential FP8 accumulation without dynamic scaling or Kahan carry.
  - **`breaks_at`:** Across all $K \in \{64..4096\}$, unscaled sequential SR suffers `0.173–0.203` relative L2 error (`57.5x` worse than Algo 1).
  - **`salvage`:** Unbiased SR removes systematic bias (`0.0135` vs `0.990`), confirming SR is necessary but insufficient without variance reduction.
  - **`closeness`:** Requires either tree reduction or a Kahan carry buffer (Algo 2) to suppress variance.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `StochRound-BF16-TreeAccum` with Ring/Tree AllReduce collectives across ZeRO-1/2 data-parallel ranks.
- [ ] Evaluate hardware PRNG throughput overhead for stochastic rounding on Blackwell/Rubin tensor cores.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 58 (FP8/BF16 Microbatch Gradient Accumulation):** `[Empirical Note — Promising]` `StochRound-BF16-TreeAccum` (`0.0030` error, `2.0x` HBM reduction) and `Compensated-FP8-Kahan-SR` (`0.0333` error, `1.94x` HBM reduction) eliminate microbatch underflow stall up to $K=4096$, falsifying sequential BF16-RTNE (`0.874` error), FP8-RTNE (`0.991` error), and unscaled sequential FP8-SR (`0.173` error) (`gradient-accumulation-microbatch-fp8/`, 9 Lean 4.36.0 theorems).
