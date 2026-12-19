# Ledger: Online Adaptive Conformal Risk Control Under Non-Stationary OOD Drift
- **Directory:** `online-crc-agent-drift/`
- **Audit Section(s):** `Audit v2 Frontier #8 (extends Sec 4.13 / Wave 13 RiskBudget-AgentRAG)`
- **Verification Contract:** `python3 online-crc-agent-drift/verify.py` (`PASS`)
- **Last Updated:** Loop 2 of 12 / Wave 16 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Online-ACD-CRC` (stationary baseline) | `[PROMISING]` | `E[R]=0.0416 <= 0.05`, `PeakR=0.0750`, `$1.934/1K` (`77.3%` savings vs Frontier 400B) | Approx (`O(1/T)` regret bound; Lean 4 verified) | Tracks finite-sample calibration variance without false shift alarms (`ph_threshold=2.20`) |
| `Online-ACD-CRC` (abrupt domain shift `5%->45%`) | `[PROMISING]` | `E[R]=0.0522`, `PostR=0.0557`, `PeakR=0.0750` (`6.3x` lower than Periodic-500 `0.4750`), `RecT=152` (`5.2x` faster than `784`), `21.8%` savings | Approx (KKT res `1.50e-16`) | Page-Hinkley step-size reset (`eta_high=0.24`) absorbs abrupt OOD shift immediately |
| `Online-ACD-CRC` (gradual drift `5%->40%`) | `[PROMISING]` | `E[R]=0.0511`, `PeakR=0.0750` (`2.5x` lower than Periodic-500 `0.1850`), `RecT=30` (`5.0x` faster than `151`), `25.7%` savings | Approx (KKT res `1.50e-16`) | Continuous martingale update tracks smooth drift without batch lag |
| `Online-ACD-CRC` (bursty adversarial spikes `75% OOD`) | `[PROMISING]` | `E[R]=0.0444 <= 0.05`, `PeakR=0.0900` (`7.8x` lower than Periodic-500 `0.7000`), `RecT=153` (`2.6x` faster than `393`), `60.1%` savings | Approx (KKT res `1.50e-16`) | Matches Periodic-500 cost savings while slashing peak spike risk `7.8x` |
| Periodic Offline Split-CRC Recalibration (`W=500`) | `[MIXED]` | Abrupt `E[R]=0.1191` / `PeakR=0.4750` / `RecT=784`; Bursty `E[R]=0.1380` / `PeakR=0.7000`; saves `33.6%-61.2%` | Finite-sample per batch only | Unprotected during inter-recalibration lag; batch labeling overhead `$0.426/batch` |
| Static Offline Split-CRC (frozen calibration) | `[NOT PROMISING]` | Collapses to `PostR=0.4231` / `PeakR=0.5000` (abrupt) and `PeakR=0.6850` (bursty); breaks `alpha=0.05` at `11%` OOD | Exchangeable-only | Violates conformal risk control immediately under non-stationary OOD shift |
| Fixed Tiny-Step Online ACI (`eta <= 0.005`, no reset) | `[NOT PROMISING]` | `RecT=710` / `PeakR=0.275` at `eta=0.005`; `RecT=1893` / `PeakR=0.440` at `eta=0.001`; never recovers at `eta=0.0005` | `O(1/(eta*T))` bound holds asymptotically | Adaptation lag dominates finite shift windows without shift-triggered step-size reset |
| Fixed High-Step Online ACI (`eta >= 0.20`, no reset) | `[NOT PROMISING]` | Stationary savings drop `89.9% -> 75.6%` (`eta=0.20`) and `67.2%` (`eta=0.80`, `E[R]=0.0651`, `tau_std=0.187`) | No | Bang-bang threshold oscillation wastes Frontier 400B budget and raises stationary risk |
| Delayed-Feedback `Online-ACD-CRC` (`delay >= 50`) | `[NOT PROMISING]` | Bursty `PeakR` rises `0.090 (delay=0) -> 0.250 (delay=50) -> 0.365 (delay=100, E[R]=0.0753) -> 0.535 (delay=400)` | Linear overshoot bound in `proofs.lean` | Cannot react before feedback arrives; short adversarial spikes slip through unadapted |

## Reusable Verified Primitives (For Other Problems)
- **`Online-ACD-CRC` Update + Page-Hinkley Shift Reset (`online-crc-agent-drift/algorithms.py:run_online_acd_crc`)**: Drop-in `O(1)` per-query adaptive conformal risk controller (`eta_base=0.03`, `eta_high=0.24`, `decay=0.94`, `ph_delta=0.04`, `ph_threshold=2.20`, `cooldown=80`) requiring zero offline recalibration batches.
- **`solve_kkt_dag_budget` (`online-crc-agent-drift/algorithms.py`)**: Closed-form `O(M)` KKT error-budget allocator across `M`-stage agentic DAGs with OOD pressure scaling (`kkt_res <= 1.50e-16`, exact union-bound sum `sum eps_i = alpha_total`).
- **Pure Lean 4 `Init` Proof Suite (`online-crc-agent-drift/proofs.lean`)**: 11 kernel-checked theorems (`0 Mathlib`, `0 sorry`, `0 custom axioms`) covering telescoping online risk regret (`online_long_run_risk_regret_bound`), monotonicity on risk violation (`threshold_monotonicity_on_risk_violation`), clipping invariant (`threshold_clip_invariant`), KKT DAG union-bound feasibility (`kkt_dag_error_budget_feasibility`), 3-stage Cauchy-Schwarz optimality (`kkt_equal_split_suboptimality`), shift-reset recovery speedup (`shift_reset_recovery_bound`), delayed-feedback overshoot (`delayed_feedback_overshoot_bound`), and cascade cost dominance (`adaptive_cascade_cost_dominance`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Static offline Split-CRC calibrated once on initial `n_cal=500` stationary queries and frozen for the remainder of the stream.
  - **`breaks_at`:** `drift_severity >= 0.15` (`post_shift_ood_rate >= 0.11`), where `PostR` jumps to `0.1171` (`2.3x` above `alpha=0.05`); reaches `PostR=0.4231` (`8.5x`) at `45%` OOD (`drift_severity=1.0`).
  - **`salvage`:** `split_crc_threshold` remains valid and exact for initializing `tau_0` on the stationary calibration prefix (`n_cal=500`) and for finite-sample exchangeable benchmarks.
  - **`closeness`:** Valid only when OOD fraction remains strictly stationary (`drift_severity <= 0.0`) or when paired with online drift tracking.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Fixed tiny-step online ACI (`eta in [0.0005, 0.005]`) with no Page-Hinkley shift-detection step-size reset under abrupt domain shift.
  - **`breaks_at`:** `eta <= 0.005` on `5% -> 45%` abrupt shift: `RecT=710` queries and `PeakR=0.275` (`5.5x` target) at `eta=0.005`; `RecT=1893` / `PeakR=0.440` at `eta=0.001`; never recovers (`RecT=3500`, `PostR=0.2426`) at `eta=0.0005`.
  - **`salvage`:** Small `eta_base` is ideal during stationary periods to minimize threshold variance (`tau_std`) and maximize cost savings.
  - **`closeness`:** Revived by coupling a small `eta_base` with a shift-triggered step-size reset (`eta_high >= 8 * eta_base`, as proven in `shift_reset_recovery_bound` and implemented in `Online-ACD-CRC`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Fixed overly large online ACI step size (`eta >= 0.20`) with no shift reset on a stationary `5% OOD` workload.
  - **`breaks_at`:** `eta >= 0.20` collapses stationary savings from `89.9%` (`eta=0.03`, `tau_std=0.055`) to `75.6%` (`eta=0.20`, `tau_std=0.131`) and `67.2%` (`eta=0.80`, `tau_std=0.187`, `E[R]=0.0651 > alpha`).
  - **`salvage`:** Large `eta_high=0.24` is highly effective transiently (with exponential decay `0.94`) immediately after a detected shift.
  - **`closeness`:** Works only under continuous rapid regime switching; fails on stationary traffic without decay back to `eta_base`.
- **`kind`:** `known_barrier`
  - **`strategy`:** `Online-ACD-CRC` under delayed ground-truth verification feedback (`delay >= 50` queries) on 250-query `75% OOD` bursty adversarial spikes.
  - **`breaks_at`:** `feedback_delay >= 50` queries: `PeakR` jumps from `0.090` (`delay=0`) to `0.250` (`delay=50`), `0.365` (`delay=100`, `E[R]=0.0753`), and `0.535` (`delay=400`, `E[R]=0.1062`), matching the linear `Delta * r_max` overshoot bound proven in `proofs.lean`.
  - **`salvage`:** Cost savings remain `50%-63%` and recovery still occurs once labels arrive; immediate-feedback streams hold `PeakR <= 0.090`.
  - **`closeness`:** Requires either low-latency automated verifiers (`delay < 25`) or an unsupervised label-free OOD shift proxy (e.g., embedding Mahalanobis distance) to trigger pre-emptive step-size resets.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Couple `Online-ACD-CRC` with an unsupervised embedding-drift detector to eliminate the `feedback_delay >= 50` bursty spike blind spot.
- [ ] Extend the 3-stage KKT coupler to multi-branch parallel tool DAGs with correlated failure modes across `tool-graph-parallel-sched`.
- [ ] Formalize probabilistic Azuma-Hoeffding concentration for martingale residual detectors directly inside Lean 4.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Audit v2 Frontier #8:** `[Empirical Note — Promising]` `Online-ACD-CRC` (rolling conformal risk martingale + Page-Hinkley step-size reset + closed-form KKT DAG coupling, `kkt_res=1.50e-16`) tracks non-stationary OOD drift without periodic recalibration batches across 4 scenarios (`5%->45%` abrupt shift: `E[R]=0.0522`, `PeakR=0.0750` vs `0.4750` Periodic-500, `RecT=152` vs `784`; bursty `75%` spikes: `E[R]=0.0444`, `PeakR=0.0900` vs `0.7000`, `60.1%` savings; stationary: `E[R]=0.0416`, `77.3%` savings), backed by 11 pure Lean 4 `Init` theorems.
- **Audit v2 Frontier #8:** `[Empirical Note — Not Promising / Falsified]` Four exact failure walls verified: static Split-CRC breaks at `11%` OOD (`PostR=0.1171`), fixed tiny-step ACI fails to recover at `eta <= 0.005` (`RecT >= 710`), fixed high-step ACI oscillates on stationary traffic at `eta >= 0.20` (`savings 89.9% -> 75.6%`, `E[R]=0.0651` at `0.80`), and delayed feedback breaks bursty spike protection at `delay >= 50` (`PeakR=0.250-0.535`).
