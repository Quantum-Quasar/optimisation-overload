# Ledger: Information-Theoretic Query-Budget & Logit-Perturbation Model Extraction Defense
- **Directory:** `model-extraction-query-rate-guard/`
- **Audit Section(s):** Wave 42 — Black-Box Model Extraction & Distillation Defense
- **Verification Contract:** `python3 model-extraction-query-rate-guard/verify.py` (`PASS`)
- **Last Updated:** Wave 42 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `InfoBudget-FisherLogitGuard`** | `[PROMISING]` | **32.0x** channel-capacity reduction (`256 -> 8` bits/q), **0.00%** benign top-1 loss, cuts attacker fidelity **89.60% -> 47.20%** | Exact (`0/250` top-1 flips) | Argmax-preserving margin capping removes dark-knowledge logprob leakage without ever flipping top-1 predictions |
| **Algo 2: `Adaptive-OOD-EntropyTarpit`** | `[PROMISING]` | **0.0000 nats** benign KL, **0.00%** benign top-1 loss, triggers on OOD at query **2**, collapses attacker fidelity to **28.80%** | Exact (`0.0` benign KL) | Sequential Mahalanobis SPRT isolates OOD extraction probes from benign ID traffic before applying tarpit obfuscation |
| **F1: `Isotropic-Gaussian-LogitNoise`** | `[NOT PROMISING]` | Small $\sigma=0.25$ broken by $M=16$ averaging (**90.00%** fidelity); large $\sigma=2.5$ causes **53.20%** benign top-1 loss | Exact Monte Carlo | Additive zero-mean noise cannot survive repeatable averaging without destroying benign argmax utility |
| **F2: `Static-QPS-Cap-Only`** | `[NOT PROMISING]` | **10.0x** rate bypass via $S=10$ Sybil accounts; raw FP32 logprobs leak **89.60%** student fidelity | Exact | Rate-limiting alone ignores per-query Fisher/MI capacity (`256` bits/q) and horizontal Sybil account splitting |

## Reusable Verified Primitives (For Other Problems)
- **`ArgMaxPreservingMarginCap`**: Deterministic logit transform keeping `argmax(z') == argmax(z)` identically while bounding channel capacity to $\le K$ bits/query. Lives in `model-extraction-query-rate-guard/simulator.py` (`guard_algo1_argmax_preserving`) and `proofs.lean` (`argmax_preserving_perturbation_zero_acc_loss`, `capacity_reduction_query_amplification`).
- **`MahalanobisSPRTTarpit`**: Sequential probability ratio test for separating OOD extraction streams from benign ID traffic with zero false-positive KL overhead. Lives in `simulator.py` (`AdaptiveOODTarpit`) and `proofs.lean` (`sprt_monotone_tarpit_escalation`, `id_benign_utility_preservation`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F1 — Adding isotropic $\mathcal{N}(0, \sigma^2)$ noise to all output logits without argmax preservation.
  - **`breaks_at`:** Two-sided failure: for $\sigma \le 0.5$, $M \ge 16$ repeated-query averaging restores `90.00%` attacker fidelity (`isotropic_noise_averaging_collapse`); for $\sigma \ge 1.5$ ($\sigma = 2.5$), benign top-1 accuracy drops by `53.20%`.
  - **`salvage`:** Perturbation must be constrained to the argmax-preserving simplex (Algo 1) or gated strictly to SPRT-flagged OOD streams (Algo 2).
  - **`closeness`:** Only usable if queries are non-repeatable AND downstream consumers tolerate $>20\%$ top-1 error.
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — Enforcing only a static per-API-key QPS cap while continuing to return unquantized FP32 top-$K$ logprobs.
  - **`breaks_at`:** Any attacker with $S \ge 2$ Sybil accounts (`sybil_qps_bypass_theorem`): $S=10$ accounts achieve `10.0x` aggregate rate and `89.60%` distillation fidelity in just 90 queries.
  - **`salvage`:** Per-key rate limiting remains useful as a secondary throttle once paired with logprob capacity capping and cross-tenant OOD clustering.
  - **`closeness`:** Only effective against single-account, hard-label-only scrapers.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Adaptive-OOD-EntropyTarpit` to cross-tenant embedding-centroid clustering to catch coordinated low-rate Sybil rings.
- [ ] Compose `InfoBudget-FisherLogitGuard` with cryptographic watermarking (`cryptographic-watermark-detect-opt/`) to prove unauthorized distillation provenance.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 42 (Model Extraction Defense):** `[Empirical Note — Promising]` `InfoBudget-FisherLogitGuard` and `Adaptive-OOD-EntropyTarpit` cut per-query logit channel capacity by `32.0x` (`256 -> 8` bits/q) with exact `0.00%` benign top-1 accuracy loss (`0.0000 nats` benign KL for Algo 2), slashing black-box distillation fidelity from `89.60%` to `47.20%` (Algo 1) and `28.80%` (Algo 2), falsifying isotropic Gaussian logit noise (`90.0%` fidelity under $M=16$ averaging at $\sigma=0.25$; `53.2%` benign loss at $\sigma=2.5$) and static QPS-only caps (`10.0x` Sybil bypass) (`model-extraction-query-rate-guard/`, 10 Lean 4.36.0 theorems).
