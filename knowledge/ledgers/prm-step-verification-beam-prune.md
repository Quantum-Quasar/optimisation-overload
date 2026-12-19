# Ledger: Process Reward Model Step-Level Beam Pruning & Compute-Optimal Branching Factor
- **Directory:** `prm-step-verification-beam-prune/`
- **Audit Section(s):** `Wave 78 — Post-Training, RLHF & Test-Time Compute`
- **Verification Contract:** `python3 prm-step-verification-beam-prune/verify.py` (`PASS`), `/usr/bin/lean prm-step-verification-beam-prune/proofs.lean` (`PASS`), `pytest -q prm-step-verification-beam-prune/` (`7 passed`)
- **Last Updated:** Loop 1 / Wave 78 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Compute-Optimal-Step-Beam-PRM`** | `[PROMISING]` | Beats Greedy W=1 (D1) by `> +12pp`, ORM Best-of-N (D2) by `> +25pp`, and Exhaustive Tree (D3) by `> +50pp` under fixed step-FLOPs with `< 1e-13` log-product parity. | Exact (`< 1e-13` log-score parity) | Requires PRM with positive step-level discrimination (`c_prm <= 0.15`) |
| **`Adaptive-Threshold-Step-Prune`** | `[PROMISING]` | Beats uniform beam Alg 1 by `> +4pp` by collapsing beam width on high-margin easy steps and reallocating expansions to bottleneck steps with `0` budget violations. | Exact budget accounting | Largest gain when per-step difficulty is non-uniform across depth |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exponential tree blowup vs beam, early-prune savings, branching failure reduction, and adaptive budget conservation. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Greedy-Step-Beam-W1`** | `[NOT PROMISING]` | Trails Alg 1 by `> 12pp` and Alg 2 by `> 18pp` because a single PRM false-positive spike at any step kills the lone beam. | Exact baseline | Fails whenever PRM spike rate `> 3%` over `D >= 8` steps |
| **Dead End D2: `ORM-Terminal-Only-BestOfN`** | `[NOT PROMISING]` | Trails Alg 1 by `> 25pp` because full-chain success decays exponentially (`prod p_d`) and wastes `D - 1` steps on early-doomed prefixes. | Exact | Fails on deep multi-step reasoning (`D >= 8`) |
| **Dead End D3: `Exhaustive-Unpruned-Tree`** | `[NOT PROMISING]` | `0%` completion rate on `D >= 8` problems as `O(b^D)` expansion exhausts step-FLOPs mid-tree. | Exact | Exponential branching wall (`3^8 = 6561 >> B`) |

## Reusable Verified Primitives (For Other Problems)
- **`compute_optimal_w_b` & `_run_beam_problem`** (`prm-step-verification-beam-prune/simulator.py`): Compute-optimal `(W*, b*)` solver and adaptive margin-gated step-level beam pruner.
- **Lean 4.36.0 Step-Beam Theorems (`prm-step-verification-beam-prune/proofs.lean`)**: 10 zero-dependency theorems (`unpruned_tree_exceeds_beam`, `branching_reduces_step_failure`, `adaptive_reallocation_conserves_expansions`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Step-wise greedy beam search (`W = 1`) spending 100% of per-step budget on branching `b`.
  - **`breaks_at`:** With `7–8%` PRM Goodhart false-positive spikes across `D = 8–12` steps, probability of surviving without a fatal early spike collapses (`> 12pp` below Alg 1).
  - **`salvage`:** Step-level PRM verification and branching `b >= 3` remain essential.
  - **`closeness`:** Retain `W* >= 3` parallel beams (`Compute-Optimal-Step-Beam-PRM`).
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D2 — Generate full `D`-step chains and score only at the end with an ORM.
  - **`breaks_at`:** At `D >= 8` with 2–3 bottleneck steps (`p_step = 0.32–0.40`), full-chain success probability drops below `0.02`, yielding `> 25pp` lower accuracy than step-level pruning.
  - **`salvage`:** Terminal verification still serves as a final tie-breaker.
  - **`closeness`:** Prune invalid prefixes step-by-step using a lightweight PRM (`c_prm = 0.12`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Unpruned BFS tree expansion (`b = 3`) without beam pruning.
  - **`breaks_at`:** By depth `d = 5` (`3^5 = 243` nodes), step-FLOPs budget `B = 160–240` is completely exhausted, yielding `0%` terminal completions.
  - **`salvage`:** Multi-branch tree exploration works once pruned to fixed width `W`.
  - **`closeness`:** Cap active frontier to `W*` via `Adaptive-Threshold-Step-Prune`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Adaptive-Threshold-Step-Prune` with `Dirichlet-Posterior-SPRT-Adaptive` (`self-consistency-early-stop-sprt/`) to early-stop outer beam ensembles once terminal consensus is reached.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 78 (PRM Step-Level Beam Pruning):** `[Empirical Note — Promising]` `Compute-Optimal-Step-Beam-PRM` and `Adaptive-Threshold-Step-Prune` beat greedy `W=1` (`> +12pp`), ORM Best-of-N (`> +25pp`), and unpruned trees (`> +50pp`) under fixed step-FLOPs with `< 1e-13` log-product parity and `10` Lean 4.36.0 proofs (`prm-step-verification-beam-prune/`).
- **Wave 78:** `[Empirical Note — Not Promising / Falsified]` Greedy `W=1` step search under PRM spikes, terminal-only ORM Best-of-N on deep chains, and unpruned BFS trees are falsified (`prm-step-verification-beam-prune/`).
