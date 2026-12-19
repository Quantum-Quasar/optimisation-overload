# Ledger: Active-Learning Preference Query Selection via RM Ensemble Disagreement
- **Directory:** `reward-model-ensemble-disagree-al/`
- **Audit Section(s):** Wave 55 — Active-Learning Preference Query Selection via Reward-Model Ensemble Epistemic Disagreement
- **Verification Contract:** `python3 reward-model-ensemble-disagree-al/verify.py` (`PASS`)
- **Last Updated:** Wave 55 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `BALD-Epistemic-AL`** | `[PROMISING]` | **`112`** labels to 90% acc (**`4.54x`** reduction vs F1), **`0.0%`** aleatoric waste, `91.10%` acc@120 | Exact FP64 + Lean 4 (`aleatoric_trap_zero_epistemic`) | Separates epistemic disagreement from aleatoric tie noise cleanly |
| **Algo 2: `Diverse-BALD-DPP-AL`** | `[PROMISING]` | **`88`** labels to 90% acc (**`5.77x`** reduction vs F1), **`95.60%`** acc@120 (`+25.1 pp`), **`0.0%`** aleatoric waste, **`0.434`** redundancy | Exact FP64 + Lean 4 (`five_x_label_compute_savings`) | Orthogonal batch diversity eliminates clone-cluster collapse at $B=12$ |
| **F1: `Uniform-Random-Labeling`** | `[NOT PROMISING]` | Needs **`508`** labels for 90% acc (`5.77x` higher labeling compute); only `70.50%` acc@120 | Exact FP64 | Wastes ~67% of budget on already-confident easy pairs |
| **F2: `Aleatoric-Entropy-Trap`** | `[NOT PROMISING]` | Wastes **`87.0%`** of first 120 labels on irreducible aleatoric noise; `66.70%` acc@120 (worse than random) | Exact FP64 + Lean 4 (`aleatoric_waste_reduces_effective_budget`) | Total entropy $H(\bar{p})$ cannot distinguish aleatoric ties from epistemic ignorance |
| **F3: `Greedy-Var-NoDiv-ClusterTrap`** | `[NOT PROMISING]` | High batch redundancy **`0.627`** (vs `0.434` for Algo 2); slower (`100` vs `88` labels) | Exact FP64 + Lean 4 (`diverse_batch_strictly_more_directions`) | Top-$B$ without diversity wastes slots on near-duplicate clusters |

## Reusable Verified Primitives (For Other Problems)
- **`RandomizedPriorBALDScorer`**: Computes $I(y; \theta | x) = H(\bar{p}) - \frac{1}{K}\sum_k H(p_k)$ over $K=5$ randomized-prior Bradley-Terry models (`reward-model-ensemble-disagree-al/simulator.py:run_al_strategy`, proved in `proofs.lean:epistemic_aleatoric_decomposition`).
- **`GreedyOrthogonalBatchDiversifier`**: Multiplicative cosine-dissimilarity suppression $(1 - 0.95 |\cos|)$ over top-BALD candidates preventing batch clone collapse (`simulator.py:run_al_strategy`, `proofs.lean:diverse_batch_strictly_more_directions`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F1 — Passive uniform random preference sampling over uncurated RLHF pools.
  - **`breaks_at`:** Pools with $\ge 60\%$ easy/redundant preference pairs: requires `508` labels vs `88` for Algo 2 (`5.77x` excess human/AI annotator compute).
  - **`salvage`:** Uniform random sampling remains useful for the tiny initial warm-start seed (`init_labels = 16`).
  - **`closeness`:** Only competitive when the entire unlabeled pool is already pre-filtered to uniform-difficulty boundary pairs.
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — Single-model or total predictive entropy $H(\bar{p})$ query selection without epistemic decomposition.
  - **`breaks_at`:** Any pool containing $\ge 10\%$ ambiguous/noisy tie pairs ($p_k \approx 0.5$): `87.0%` of the first 120 labels are wasted on unlearnable aleatoric noise, dropping acc@120 to `66.70%` (below random `70.50%`).
  - **`salvage`:** Total entropy $H(\bar{p})$ is the first term of BALD; subtracting $\frac{1}{K}\sum_k H(p_k)$ immediately fixes the trap.
  - **`closeness`:** Only viable in noiseless, deterministic oracle settings with zero aleatoric ambiguity.
- **`kind`:** `gap`
  - **`strategy`:** F3 — Greedy top-$B$ ensemble variance without batch diversity.
  - **`breaks_at`:** Batch size $B \ge 8$ with near-duplicate prompt clusters: batch redundancy rises to `0.627` (vs `0.434` for Algo 2), wasting batch capacity and lagging Algo 2 (`100` vs `88` labels).
  - **`salvage`:** Ensemble variance strongly filters aleatoric noise (`0.0%` waste) and works well for $B=1$ sequential acquisition.
  - **`closeness`:** Only optimal when acquiring 1 label per retrain ($B=1$) or when pool items are pre-deduplicated.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Diverse-BALD-DPP-AL` to LoRA-head reward-model ensembles sharing a single frozen LLM backbone for <5% inference overhead.
- [ ] Compose with online DPO/GRPO rollout generation to actively synthesize high-disagreement prompt pairs.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 55 (RM Ensemble Epistemic Active Learning):** `[Empirical Note — Promising]` `Diverse-BALD-DPP-AL` cuts preference labeling compute by **`5.77x`** (`88` vs `508` labels for 90% accuracy), achieves `95.60%` acc@120 (`+25.1 pp` vs random) with `0.0%` aleatoric noise waste, and cuts batch redundancy by `30.8%` vs non-diverse variance, falsifying total-entropy querying (`87.0%` aleatoric trap) (`reward-model-ensemble-disagree-al/`, 9 Lean 4.36.0 theorems).
