# Ledger: Confidence-Calibrated Multi-Tier LLM Cascade Routing (8B -> 70B -> 405B)
- **Directory:** `cascade-router-small-large-llm/`
- **Audit Section(s):** `Sec 6.4`
- **Verification Contract:** `python3 cascade-router-small-large-llm/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Calibrated-DP-Cascade-Router` | `[PROMISING]` | `6.10x` cost cut (`$0.82/M` vs `$5.00/M`), `0.00%` quality loss (`97.37%` vs `97.32%`), `54.4 ms` avg lat, ECE `0.0132` | Yes (`<0.5%` SLA, exact conservation) | PAVA isotonic calibration removes 8B/70B overconfidence; backward Bellman DP optimizes exact deferral thresholds |
| `Risk-Controlled-Conformal-Cascade` | `[PROMISING]` | `4.03x` cost cut (`$1.24/M` vs `$5.00/M`), `0.00%` quality loss (`97.97%` acc), `67.8 ms` avg lat, ECE `0.0132` | Yes (`<0.5%` SLA) | Finite-sample additive excess-error budget guarantees worst-case quality floor across both deferral stages |
| `Uncalibrated-Raw-Threshold-Cascade` | `[NOT PROMISING]` | `5.60%` quality loss (`91.72%` acc — 11x over `0.5%` SLA), raw ECE `0.1083` | No (SLA breach) | Uncalibrated small-model overconfidence accepts wrong hard answers at `tau_raw = 0.72` |
| `Static-2Tier-Length-Heuristic` | `[NOT PROMISING]` | `15.07%` quality loss (`82.25%` acc), only `1.66x` cost cut (`$3.01/M`) | No (severe loss) | Prompt length anti-correlates with reasoning difficulty (short math -> 8B, long summary -> 405B) |
| `Always-70B-Uniform` | `[NOT PROMISING]` | `5.93%` quality loss (`91.38%` vs `97.32%`), `6.25x` cost cut | No (SLA breach) | Uniform 70B cannot recover frontier 405B accuracy on the 15% hard reasoning slice |

## Reusable Verified Primitives (For Other Problems)
- **PAVA Isotonic Confidence Calibrator (`fit_isotonic_calibrator`, Lean: `bellman_acceptance_monotone`)**: Linear-time $O(B)$ monotone probability calibration cutting 8B ECE by `8.2x` (`0.1083 -> 0.0132`).
- **Backward Bellman Lagrangian Deferral DP (`solve_dp_thresholds`, Lean: `lagrangian_threshold_monotone`)**: Exact multi-tier deferral threshold solver tracing the Pareto cost-quality frontier.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Uncalibrated-Raw-Threshold-Cascade` — Applying fixed thresholds (`0.72`/`0.75`) directly to raw softmax confidence from 8B and 70B tiers.
  - **`breaks_at`:** Any tier with positive overconfidence bias (`ECE >= 0.10`): 8B accepts `81.0%` of queries including hard misses, blowing past the `0.50%` quality-loss SLA (`5.60%` loss).
  - **`salvage`:** The 3-tier cascade execution path itself works cleanly once raw scores pass through `fit_isotonic_calibrator`.
  - **`closeness`:** Only viable if base models are already temperature-calibrated (`ECE < 0.02`) on the exact production query distribution.
- **`kind`:** `false_step`
  - **`strategy`:** `Static-2Tier-Length-Heuristic` — Routing short prompts (`<= 950` tokens) to 8B and long prompts to 405B while skipping 70B.
  - **`breaks_at`:** Mixed workloads containing short hard reasoning/math prompts (`~380` tokens) and long easy extraction prompts (`~1,400` tokens), causing `15.07%` quality loss and only `1.66x` cost savings.
  - **`salvage`:** Zero-latency pre-routing concept is useful only when paired with a semantic difficulty classifier, not token length.
  - **`closeness`:** Could only work on homogeneous tasks where difficulty scales strictly monotonically with prompt length.
- **`kind`:** `known_barrier`
  - **`strategy`:** `Always-70B-Uniform` — Replacing 405B globally with 70B to cut cost `6.25x`.
  - **`breaks_at`:** Workloads with $\ge 10\%$ hard reasoning queries where 70B trails 405B by `>30pp` (`58%` vs `90%`), producing `5.93%` aggregate accuracy loss.
  - **`salvage`:** 70B serves as an effective middle tier (`38.3%` traffic share) inside a calibrated 3-tier cascade.
  - **`closeness`:** Viable only for pure easy/medium workloads (`<1%` hard queries) or relaxed `>6%` quality-loss budgets.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Online sliding-window PAVA recalibration under non-stationary domain drift (e.g., sudden shift to code/math traffic).
- [ ] Speculative parallel prefill of 70B while 8B decodes the first 16 tokens to cut cascade deferral tail latency.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 6.4:** `[Empirical Note — Promising]` Isotonic-calibrated backward Bellman DP cascade (`cascade-router-small-large-llm/`) cuts 8B->70B->405B serving cost by `6.10x` (`$0.82/M` vs `$5.00/M`) at `0.00%` quality loss (`ECE = 0.0132`).
- **Section 6.4:** `[Empirical Note — Not Promising / Falsified]` Uncalibrated raw-threshold cascades (`5.60%` quality loss), length-heuristic routing (`15.07%` loss), and uniform 70B (`5.93%` loss) are falsified against `<0.5%` quality-loss SLAs.
