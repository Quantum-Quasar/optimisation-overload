# Ledger: Online Gradient Noise Scale (GNS) Dynamic Critical-Batch-Size Controller
- **Directory:** `batch-size-critical-noise-scale/`
- **Audit Section(s):** Wave 58 — Dynamic Critical Batch Size Control Without Crossing the Sample-Efficiency Cliff
- **Verification Contract:** `python3 batch-size-critical-noise-scale/verify.py` (`PASS`)
- **Last Updated:** Wave 58 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `Online-GNS-CritBatch-Controller`** | `[PROMISING]` | **`44.8%`** lower Pareto cost (`4,053.6` vs `7,344.0`), **`50.6%`** fewer examples (`2,528` vs `5,120`), **`1.46x`** faster wall time (`0.3051s`), `3` switches | Exact two-scale inversion + Lean 4 (`two_scale_gns_cancels_noise`) | EMA-smoothed split-batch GNS tracks $B_{\text{noise}}(t)$ smoothly with 2x hysteresis |
| **Algo 2: `Pareto-Cost-GNS-Controller`** | `[PROMISING]` | **`44.1%`** lower Pareto cost (`4,104.0`), **`46.9%`** fewer examples (`2,720`), fastest wall time (**`0.2768s`**, `1.61x` vs baseline), `2` switches | Exact Pareto knee + Lean 4 (`larger_batch_amortizes_comm_latency`) | Closed-form $\sqrt{(t_{\text{comm}}/t_{\text{comp}})\hat{B}_{\text{noise}}(t)}$ balances AllReduce latency and sample efficiency |
| **F1: `MegaBatch-Past-Cliff`** | `[NOT PROMISING]` | **`18,432`** examples (**`7.29x`** waste vs Algo 1), **`5.59x`** worse Pareto cost (`22,658.4`) | Exact FP64 + Lean 4 (`past_cliff_9x_token_waste`) | Fixed $B=2048$ exceeds early $B_{\text{noise}}$ by $>10\times$, burning compute past the cliff |
| **F2: `TinyBatch-Starved-Throughput`** | `[NOT PROMISING]` | **`218`** steps (`12.8x`), **`2.7555s`** wall time (**`9.03x`** slower than Algo 1), **`4.26x`** worse Pareto cost (`17,265.6`) | Exact FP64 + Lean 4 (`below_cliff_9x_step_explosion`) | Fixed $B=16$ cannot amortize `12ms` per-step communication latency |
| **F3: `Unsmoothed-SingleStep-GNS`** | `[NOT PROMISING]` | **`11`** batch switches in 17 steps (thrashing), **`9,184`** examples (`3.63x` waste), **`2.97x`** worse Pareto cost (`12,040.8`) | Exact FP64 | Single-step $\|G_{B/2}\|^2 - \|G_B\|^2$ noise causes wild batch jumps |

## Reusable Verified Primitives (For Other Problems)
- **`TwoScaleSplitBatchGNSEstimator`**: Zero-extra-compute unbiased estimator of $(\text{tr}(\Sigma), \|G\|^2)$ from half-batch gradient norms (`batch-size-critical-noise-scale/simulator.py:estimate_two_scale_gns`, proved in `proofs.lean:two_scale_gns_cancels_noise`, `two_scale_gns_recovers_variance`).
- **`ParetoKneeBatchController`**: Hysteresis-damped power-of-2 batch scheduler targeting $\sqrt{(t_{\text{comm}}/t_{\text{comp}})\hat{B}_{\text{noise}}(t)}$ within $[B_{\min}, B_{\max}]$ (`simulator.py:run_gns_controller`, proved in `proofs.lean:controller_clamping_bounds`, `dynamic_batch_monotone_in_gns`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** F1 — `MegaBatch-Past-Cliff`: fix $B = 2048$ from step 0 to maximize raw hardware examples/sec (`21,805.8 ex/s`).
  - **`breaks_at`:** Early training where $B_{\text{noise}}(t) \ll 2048$: raw throughput is highest, yet total examples explode to `18,432` (`7.29x` Algo 1) and wall time (`0.8453s`) is still `2.77x` slower than Algo 1!
  - **`salvage`:** $B = 2048$ becomes efficient only in late training once $B_{\text{noise}}(t)$ grows past $\sim 1000$.
  - **`closeness`:** Only viable if initialized from a warm checkpoint where $B_{\text{noise}} \ge 1000$.
- **`kind`:** `hardware_wall`
  - **`strategy`:** F2 — `TinyBatch-Starved-Throughput`: fix $B = 16$ throughout to stay strictly below $B_{\text{noise}}$.
  - **`breaks_at`:** Any cluster with fixed step/AllReduce latency $t_{\text{comm}} \ge 10\text{ ms}$: throughput collapses to `1,265.8 ex/s` (`9.03x` slower wall-clock time than Algo 1).
  - **`salvage`:** Confirms small batches are optimal only during the earliest steps when $B_{\text{noise}}$ is small.
  - **`closeness`:** Only viable on single-device runs with negligible launch/communication overhead ($t_{\text{comm}} \approx 0$).
- **`kind`:** `false_step`
  - **`strategy`:** F3 — `Unsmoothed-SingleStep-GNS`: feed raw 1-step two-scale GNS estimates directly into the batch-size controller without EMA or hysteresis.
  - **`breaks_at`:** Every step where noisy $\hat{G}^2 \approx 0$: triggers `11` batch switches in `17` steps, inflating examples `3.63x` (`9,184` vs `2,528`) and Pareto cost `2.97x` (`12,040.8`).
  - **`salvage`:** The exact two-scale estimator works cleanly once wrapped in EMA ($\beta = 0.85$) and 2x hysteresis (Algo 1 & Algo 2).
  - **`closeness`:** Requires EMA smoothing over $\ge 10$ steps plus a positive denominator floor.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Online-GNS-CritBatch-Controller` with Lab 2 (`StochRound-BF16-TreeAccum`) to scale microbatch accumulation $K(t)$ dynamically as $B(t)$ ramps up.
- [ ] Compose with Lab 3 (`WSD-SqrtDecay-Branch`) to test whether late-stage batch-size increases can replace part of LR cooldown.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 58 (Online GNS Dynamic Critical Batch Size):** `[Empirical Note — Promising]` `Online-GNS-CritBatch-Controller` and `Pareto-Cost-GNS-Controller` cut joint compute-time Pareto cost by **`44.1%–44.8%`** and total examples by **`46.9%–50.6%`** over tuned `Fixed-MidBatch-256` while accelerating wall-clock convergence by **`1.46x–1.61x`**, falsifying fixed mega-batch (`7.29x` example waste), fixed tiny-batch (`9.03x` wall-clock slowdown), and unsmoothed 1-step GNS (`11` switches, `2.97x` Pareto cost) (`batch-size-critical-noise-scale/`, 9 Lean 4.36.0 theorems).
