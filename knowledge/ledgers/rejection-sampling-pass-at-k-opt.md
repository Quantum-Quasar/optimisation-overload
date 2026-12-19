# Ledger: Rejection Sampling `pass@k` Compute Allocation Across Problem Difficulty Strata
- **Directory:** `rejection-sampling-pass-at-k-opt/`
- **Audit Section(s):** `Wave 78 — Post-Training, RLHF & Test-Time Compute`
- **Verification Contract:** `python3 rejection-sampling-pass-at-k-opt/verify.py` (`PASS`), `/usr/bin/lean rejection-sampling-pass-at-k-opt/proofs.lean` (`PASS`), `pytest -q rejection-sampling-pass-at-k-opt/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 78 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Waterfill-Concave-PassAtK`** | `[PROMISING]` | Matches exhaustive DP global optimum to `< 1e-13` FP64 parity; beats Uniform (D1) by `> +4pp`, Inverse-Difficulty (D2) by `> +18pp`, and Easy-First (D3) by `> +14pp`. | Exact (`< 1e-13` DP parity) | Globally optimal for static allocation when stratum `p_s` is known |
| **`Online-Empirical-Bayes-PassAtK`** | `[PROMISING]` | Surpasses even offline static Waterfill (Alg 1) by `> +3pp` and Uniform (D1) by `> +8pp` without knowing `p_s`, via verified early-stopping and dynamic budget recycling. | Exact budget accounting | Requires an online exact verifier (unit tests / math checker) |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving discrete concavity, easy saturation, uniform suboptimality, early-stop sample savings, and exchange optimality. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Uniform-K-Allocation`** | `[NOT PROMISING]` | Trails Alg 1 by `> 4pp` and Alg 2 by `> 8pp` due to over-sampling already-saturated easy problems. | Exact baseline | Suboptimal whenever strata span wide `p_s` ranges |
| **Dead End D2: `Inverse-Difficulty-Greedy`** | `[NOT PROMISING]` | Trails Alg 1 by `> 18pp` and Alg 2 by `> 22pp` by dumping compute onto near-impossible (`p <= 0.004`) problems. | Exact | `1/p` diverges on near-zero-probability frontier problems |
| **Dead End D3: `Easy-First-Proportional`** | `[NOT PROMISING]` | Trails Alg 1 by `> 14pp` and Alg 2 by `> 18pp` by concentrating samples on easy strata already near `100%`. | Exact | Ignores diminishing marginal returns `(1 - p)^k p` |

## Reusable Verified Primitives (For Other Problems)
- **`waterfill_allocate` & `_simulate_online_eb_pass_at_k`** (`rejection-sampling-pass-at-k-opt/simulator.py`): Heap-based $O(B \log M)$ globally optimal discrete concave allocator and online Empirical Bayes verified early-stop recycler.
- **Lean 4.36.0 `pass@k` Theorems (`rejection-sampling-pass-at-k-opt/proofs.lean`)**: 10 zero-dependency theorems (`marginal_gain_strictly_decreasing`, `uniform_suboptimal_vs_waterfill_transfer`, `discrete_exchange_strictly_improves`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Uniform `k` samples allocated to every problem regardless of difficulty.
  - **`breaks_at`:** When easy strata (`p >= 0.78`) saturate by `k = 3`, remaining `k - 3` samples yield `< 1%` marginal gain while medium-hard strata (`p = 0.06–0.25`) remain starved (`> 8pp` below Alg 2).
  - **`salvage`:** Uniform probing for `k_0 = 2` is useful as a Stage-1 difficulty probe.
  - **`closeness`:** Switch to `Online-Empirical-Bayes-PassAtK` after a 2-sample probe.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Allocate samples proportional to `1 / p_s` (inverse difficulty).
  - **`breaks_at`:** Any dataset with `>= 10%` ultra-hard/frontier problems (`p <= 0.004`) absorbs `> 75%` of the sample budget while yielding `< 5%` solve rate (`> 18pp` below Alg 1).
  - **`salvage`:** Medium-hard problems do need more samples than easy problems.
  - **`closeness`:** Allocate by marginal gain `p_s (1 - p_s)^k` (`Waterfill-Concave-PassAtK`), not `1 / p_s`.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Allocate samples proportional to `p_s`.
  - **`breaks_at`:** Dumps compute onto `p >= 0.78` strata where `(1 - p)^k` is already negligible, losing `> 14pp` vs Alg 1.
  - **`salvage`:** Initial priority at `k = 0` is indeed proportional to `p_s`.
  - **`closeness`:** Decay priority by `(1 - p_s)^k` after each sample (`Waterfill-Concave-PassAtK`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Online-Empirical-Bayes-PassAtK` with `Token-Level-DrGRPO-ZeroVarSkip` (`grpo-advantage-norm-length-bias/`) to construct balanced RLVR training curricula with high non-zero-variance group yield.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 78 (Rejection Sampling `pass@k` Allocation):** `[Empirical Note — Promising]` `Waterfill-Concave-PassAtK` (`< 1e-13` DP global-optimality parity) and `Online-Empirical-Bayes-PassAtK` (verified early-stop recycling) beat uniform (`> +8pp`), inverse-difficulty (`> +22pp`), and easy-first (`> +18pp`) allocation with `10` Lean 4.36.0 proofs (`rejection-sampling-pass-at-k-opt/`).
- **Wave 78:** `[Empirical Note — Not Promising / Falsified]` Uniform `k`, `1/p` inverse-difficulty greedy, and `p`-proportional allocation are falsified (`rejection-sampling-pass-at-k-opt/`).
