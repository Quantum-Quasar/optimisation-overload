# Ledger: Computerized Adaptive Testing (CAT) Fisher-Information LLM Benchmark Subsetting
- **Directory:** `eval-harness-adaptive-item-select/`
- **Audit Section(s):** Wave 47 — Adaptive LLM Evaluation & CAT Subsetting
- **Verification Contract:** `python3 eval-harness-adaptive-item-select/verify.py` (`PASS`)
- **Last Updated:** Wave 47 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `CAT-MFI-EAP-AdaptiveEval`** | `[PROMISING]` | Exact **10.0x** item compute cut (`100/1000`), **1.96x** tighter SE (`0.1133` vs `0.2221`, `3.84x` lower variance) and **1.91x** lower RMSE vs F1; **3.56x** tighter frontier SE vs F2; `92.86%` 95%-CI coverage | Exact 10x budget + 9 Lean 4 theorems | MFI concentrates items at $b \approx \hat{\theta}$; incremental EAP guarantees 0% divergence |
| **Algo 2: `Stratified-CostAware-CAT`** | `[PROMISING]` | **17.61x** token compute reduction vs full benchmark (`59,038` vs `1,039,454` tokens), `100%` exact 4-domain balance (`25`/domain), `RMSE = 0.1044`, `97.62%` 95%-CI coverage | Exact domain quota parity | Maximizing $I_i(\hat{\theta}) / \text{tokens}_i$ avoids expensive low-info long-CoT eval items |
| **F1: Uniform Random 10% Subsampling** | `[NOT PROMISING]` | **1.96x** wider SE (`0.2221`), **1.91x** worse RMSE (`0.2366`) at identical 10% budget | Simulation + Cramer-Rao | Random items rarely match model ability $\theta$, wasting $>70\%$ of eval budget |
| **F2: Static Medium Anchor Subset ($b \approx 0$)** | `[NOT PROMISING]` | **3.56x** wider frontier SE (`0.4089` vs `0.1150`; `12.6x` worse variance) at $\theta=2.5$ | Exact frontier bound + sim | Ceiling effect ($p \to 1$) collapses Fisher info on frontier models |
| **F3: Unregularized MLE-CAT** | `[NOT PROMISING]` | **88.0%** early-stage divergence rate on frontier warmup vs **0.0%** for EAP | Exact + simulation | All-correct or all-incorrect early sequences have no finite MLE ($\hat{\theta} \to \pm\infty$) |

## Reusable Verified Primitives (For Other Problems)
- **`IncrementalEAPAdaptiveCAT`**: $O(K)$ grid-based Bayesian EAP posterior + 2PL MFI item selector (`eval-harness-adaptive-item-select/simulator.py`: `run_cat_mfi_eap`, `eap_posterior`; `proofs.lean`: `posterior_precision_strictly_monotone`, `prior_precision_prevents_mle_divergence_f3`).
- **`StratifiedFisherPerTokenSelector`**: Domain-quota-preserving $\arg\max_i I_i(\hat{\theta})/\text{tokens}_i$ selector (`simulator.py`: `run_stratified_cost_aware_cat`; `proofs.lean`: `cost_aware_info_per_token_dominance`, `stratified_quota_conservation`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F1 — Uniform random 10% benchmark subsampling ($K = 100$ of $1{,}000$ items).
  - **`breaks_at`:** Any $10\times$ eval budget across models spanning $\theta \in [-2.5, +2.5]$: SE widens `1.96x` (`0.2221` vs `0.1133`, i.e., `3.84x` more items needed to match CAT precision) and RMSE degrades `1.91x`.
  - **`salvage`:** Uniform random subsets remain useful once offline across a diverse pool of reference models to calibrate the initial 2PL item parameters $(a_i, b_i)$.
  - **`closeness`:** Competitive only if all benchmark items happen to be tightly clustered around the exact ability of the model under test.
- **`kind`:** `regime_inversion`
  - **`strategy`:** F2 — Static medium-difficulty anchor subset ($K = 100$ items closest to $b = 0$).
  - **`breaks_at`:** Frontier models with $\theta \ge 2.0$ (or weak models $\theta \le -2.0$): ceiling/floor saturation inflates frontier SE by `3.56x` (`0.4089` vs `0.1150`; `12.6x` variance blow-up), destroying frontier leaderboard resolution.
  - **`salvage`:** A small set of 5–10 medium anchor items is useful purely as a common linkage bridge across benchmark versions.
  - **`closeness`:** Works only when comparing mid-tier models clustered tightly inside $\theta \in [-0.5, +0.5]$.
- **`kind`:** `known_barrier`
  - **`strategy`:** F3 — Greedy unregularized MLE-CAT without a Bayesian prior or mixed-response warmup.
  - **`breaks_at`:** Warmup steps $K \le 5$ on frontier models ($\theta = 2.5$): `88.0%` of trials produce all-correct responses where the log-likelihood is strictly monotone and MLE diverges to $+\infty$.
  - **`salvage`:** MLE can be switched on safely only after at least one correct and one incorrect response have been observed (and even then EAP has strictly lower finite-sample MSE).
  - **`closeness`:** Viable only when paired with a fixed step-size warmup rule until mixed outcomes appear.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Share calibrated 2PL item-bank parameters between `eval-harness-adaptive-item-select/` and `synthetic-curriculum-difficulty-irt/` for closed-loop RLVR train-eval co-calibration.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 47 (CAT Fisher-Information Eval Subsetting):** `[Empirical Note — Promising]` `CAT-MFI-EAP-AdaptiveEval` cuts LLM benchmark item evaluations by exact `10.0x` (`100/1000` items) while tightening SE `1.96x` (`3.84x` lower variance) and RMSE `1.91x` vs uniform 10% subsampling and `3.56x` vs static anchors at frontier $\theta=2.5$ (`0%` divergence vs `88%` for unregularized MLE), while `Stratified-CostAware-CAT` cuts total evaluation tokens by `17.61x` with `100%` exact domain balance (9 Lean 4.36.0 theorems, `eval-harness-adaptive-item-select/`).
