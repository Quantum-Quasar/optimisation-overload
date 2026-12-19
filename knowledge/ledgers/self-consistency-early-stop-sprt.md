# Ledger: Sequential Probability Ratio Test (SPRT) Early Stopping for Self-Consistency Majority Voting
- **Directory:** `self-consistency-early-stop-sprt/`
- **Audit Section(s):** `Wave 78 — Post-Training, RLHF & Test-Time Compute`
- **Verification Contract:** `python3 self-consistency-early-stop-sprt/verify.py` (`PASS`), `/usr/bin/lean self-consistency-early-stop-sprt/proofs.lean` (`PASS`), `pytest -q self-consistency-early-stop-sprt/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 78 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Wald-SPRT-Majority-Stop`** | `[PROMISING]` | Cuts average self-consistency samples by `> 32% (up to 48%)` vs Full SC (D1) while matching full `N_max` accuracy within `<= 2.5pp` and beating D2/D3 by `> +4pp` to `+6pp` on hard strata. | Exact (`< 1e-13` LLR parity) | Optimal for binary / 2-dominant-mode answer distributions |
| **`Dirichlet-Posterior-SPRT-Adaptive`** | `[PROMISING]` | Cuts average samples by `> 30% (up to 49.5%)` vs Full SC (D1) while matching full `N_max` accuracy within `<= 2.0pp` and beating D2 (`> +6pp`) and D3 (`> +8pp`) on hard multi-way strata. | Exact budget & pigeonhole stop | Tail-dispersion guard prevents premature stopping on fragmented multi-way splits |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `N_max` budget safety, pigeonhole irreversible-lead stopping, unanimous streak monotonicity, and `> 68%` mixed-workload savings. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Fixed-Budget-Full-SC`** | `[NOT PROMISING]` | `0%` compute savings; wastes `> 2x` test-time tokens continuing to draw chains after consensus is statistically irreversible. | Exact baseline | Wasteful on mixed easy/medium/hard query streams |
| **Dead End D2: `Naive-Fixed-Margin-Stop`** | `[NOT PROMISING]` | Stops prematurely at `n = 2` (`c1 = 2, c2 = 0`) on noisy distractor streaks, losing `> 6pp` hard-stratum accuracy vs Alg 2. | Exact | Unnormalized lead margin ignores sample size `n` and tail mass |
| **Dead End D3: `Fixed-Tiny-N-Truncate`** | `[NOT PROMISING]` | Fixed `N = 6` truncation loses `> 8pp` hard-stratum accuracy vs Alg 2 on close-race problems. | Exact | Cannot resolve close-margin hard problems (`p1 = 0.36, p2 = 0.23`) |

## Reusable Verified Primitives (For Other Problems)
- **`wald_llr` & `_run_problem`** (`self-consistency-early-stop-sprt/simulator.py`): Exact Wald SPRT log-likelihood ratio + pigeonhole irreversible-lead stopper + Dirichlet tail-dispersion guard.
- **Lean 4.36.0 SPRT Theorems (`self-consistency-early-stop-sprt/proofs.lean`)**: 10 zero-dependency theorems (`majority_implies_irreversible_lead`, `sprt_never_exceeds_nmax`, `mixed_workload_saves_over_68pct`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Always draw all `N_max = 48–64` self-consistency traces per query.
  - **`breaks_at`:** On mixed workloads (`30–45%` easy queries), draws `48–64` traces when consensus is settled by `n = 5–10`, wasting `> 30% (up to 49.5%)` of total test-time compute (`0%` savings).
  - **`salvage`:** High `N_max` cap remains valuable for close-race hard problems.
  - **`closeness`:** Gate termination with `Dirichlet-Posterior-SPRT-Adaptive`.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Stop as soon as `c_1 - c_2 >= 2`.
  - **`breaks_at`:** Triggers immediately at `n = 2` whenever two consecutive wrong distractors match (`p_wrong^2`), dropping hard-stratum accuracy by `> 6pp` vs Alg 2.
  - **`salvage`:** Lead margin `c_1 - c_2` is a key sufficient statistic when properly scaled by log-odds.
  - **`closeness`:** Replace raw margin with Wald LLR + minimum probe `n >= 4` (`Dirichlet-Posterior-SPRT-Adaptive`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Truncate all queries uniformly to `N = 6`.
  - **`breaks_at`:** On hard close-race strata (`p_1 = 0.36–0.40, p_2 = 0.23–0.26`), `N = 6` lacks statistical power to separate the true mode, losing `> 8pp` hard accuracy vs Alg 2.
  - **`salvage`:** `N = 5–6` is sufficient for unanimous easy queries.
  - **`closeness`:** Use adaptive SPRT so easy queries stop at `n = 5` while hard queries dynamically expand up to `N_max`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Dirichlet-Posterior-SPRT-Adaptive` with `FLOP-Optimal-PRM-Weighted-Vote` (`best-of-n-weighted-majority-vote/`) to run weighted-vote SPRT using PRM confidence scores.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 78 (SPRT Self-Consistency Early Stopping):** `[Empirical Note — Promising]` `Wald-SPRT-Majority-Stop` and `Dirichlet-Posterior-SPRT-Adaptive` cut average self-consistency samples by `> 30% (up to 49.5%)` with `< 1e-13` FP64 LLR parity, matching full `N_max` accuracy within `<= 2pp`, beating naive-margin (`> +6pp`) and tiny-N (`> +8pp`) on hard strata, and passing `10` Lean 4.36.0 proofs (`self-consistency-early-stop-sprt/`).
- **Wave 78:** `[Empirical Note — Not Promising / Falsified]` Fixed full-budget SC (`0%` savings), naive `c1 - c2 >= 2` margin stopping, and uniform tiny-N (`N = 6`) truncation are falsified (`self-consistency-early-stop-sprt/`).
