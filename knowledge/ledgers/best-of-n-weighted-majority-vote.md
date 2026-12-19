# Ledger: Optimal Compute Allocation for Best-of-N, PRM-Weighted Voting & Self-Refinement
- **Directory:** `best-of-n-weighted-majority-vote/`
- **Audit Section(s):** `Wave 68 — Optimal Compute Allocation: Best-of-N, PRM-Weighted Voting & Self-Refinement`
- **Verification Contract:** `python3 best-of-n-weighted-majority-vote/verify.py` (`PASS`), `/usr/bin/lean best-of-n-weighted-majority-vote/proofs.lean` (`PASS`), `pytest -q best-of-n-weighted-majority-vote/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 68 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`FLOP-Optimal-PRM-Weighted-Vote`** | `[PROMISING]` | Beats D1 by `> +15pp`, D2 by `> +15pp`, and D3 by `> +8pp` under identical fixed FLOPs with `< 1e-13` FP64 log-sum-exp vote parity and `0` budget violations. | Exact (`< 1e-13` vote parity) | Requires lightweight PRM (`c_prm <= 0.20`) with positive signal separation |
| **`Adaptive-Hybrid-Refine-Vote`** | `[PROMISING]` | Beats Alg 1 by `> +8pp` and D3 by `> +35pp` while cutting average FLOPs by `> 15%` on mixed easy/hard workloads via consensus early stopping + targeted PRM-guided refinement. | Exact budget accounting | Highest efficiency gain on heterogeneous difficulty distributions |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving budget conservation, wrong-mode recovery, Goodhart spike scaling, and early-stop FLOPs savings. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Unweighted-Majority-Vote`** | `[NOT PROMISING]` | Trails Alg 1 by `> 15pp` and Alg 2 by `> 30pp` across hard benchmarks because wrong distractor modes dominate raw counts. | Exact baseline | Fails whenever `p_wrong_mode > p_correct` |
| **Dead End D2: `Pure-BestOfN-Argmax-PRM`** | `[NOT PROMISING]` | Trails Alg 1 by `> 15pp` and Alg 2 by `> 40pp` because `5–6%` PRM Goodhart false-positive spikes hijack `argmax` at `N >= 25`. | Exact | Single-sample `argmax` amplifies reward-hacking tails with `N` |
| **Dead End D3: `Pure-Sequential-SelfRefine`** | `[NOT PROMISING]` | Trails Alg 1 by `> 8pp` and Alg 2 by `> 35pp` due to zero parallel diversity and sycophantic self-doubt answer flips. | Exact | Single-chain sequential compute cannot escape wrong basins |

## Reusable Verified Primitives (For Other Problems)
- **`weighted_majority_vote_exact` & `evaluate_workload`** (`best-of-n-weighted-majority-vote/simulator.py`): Log-sum-exp stabilized PRM-weighted voting and fixed-FLOPs test-time compute allocator.
- **Lean 4.36.0 Compute Allocation Theorems (`best-of-n-weighted-majority-vote/proofs.lean`)**: 10 zero-dependency theorems (`weighted_vote_dominates_unweighted`, `early_stop_strictly_saves_flops`, `hybrid_budget_conservation`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Spend 100% of test-time FLOPs on raw Best-of-N generation with unweighted majority voting.
  - **`breaks_at`:** Whenever a wrong distractor mode has `p_wrong_mode > p_correct` (e.g., `0.34 > 0.22` on MATH-L5), accuracy drops `> 15pp` below Alg 1 (`> 30pp` below Alg 2) and worsens as `N` grows.
  - **`salvage`:** Parallel sample diversity remains essential.
  - **`closeness`:** Allocate `~13%` of FLOPs to lightweight PRM scoring (`FLOP-Optimal-PRM-Weighted-Vote`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Select the single highest-PRM-scoring trace (`argmax_i s_i`) without majority aggregation.
  - **`breaks_at`:** At `N >= 25` with `5–6%` PRM reward-hacking false-positive rate, expected outlier count exceeds `1.2`, hijacking `argmax` (`> 15pp` below Alg 1, `> 40pp` below Alg 2).
  - **`salvage`:** PRM step scores carry strong discriminative signal in aggregate.
  - **`closeness`:** Replace `argmax` with temperature-calibrated log-PRM weighted majority voting (`tau = 1.15`).
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D3 — Allocate 100% of FLOPs to a single sequential self-refinement chain.
  - **`breaks_at`:** Without parallel sampling or PRM gating, `18%` self-doubt flip rate and low `11%` unguided recovery yield `> 35pp` lower accuracy than `Adaptive-Hybrid-Refine-Vote`.
  - **`salvage`:** PRM-guided refinement works well on top-`k` candidates after an initial parallel probe.
  - **`closeness`:** Use `Adaptive-Hybrid-Refine-Vote` to pair parallel probing with targeted PRM-guided refinement.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Adaptive-Hybrid-Refine-Vote` with `BudgetForce-Entropy-WaitGate` (`long-cot-budget-forcing-entropy/`) to cut per-sample token cost by `>= 40%` and double effective `N` within the same FLOPs budget.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 68 (Test-Time Compute Allocation):** `[Empirical Note — Promising]` `FLOP-Optimal-PRM-Weighted-Vote` and `Adaptive-Hybrid-Refine-Vote` beat unweighted majority (`> +30pp`), pure PRM argmax (`> +40pp`), and sequential self-refinement (`> +35pp`) under fixed FLOPs with `< 1e-13` FP64 vote parity and `10` Lean 4.36.0 proofs (`best-of-n-weighted-majority-vote/`).
- **Wave 68:** `[Empirical Note — Not Promising / Falsified]` Unweighted majority voting under wrong-mode dominance, pure PRM argmax under Goodhart spikes, and pure sequential self-refinement are falsified (`best-of-n-weighted-majority-vote/`).
