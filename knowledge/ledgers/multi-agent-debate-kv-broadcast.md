# Ledger: Multi-Agent Debate Shared-Prefix Multicast KV-Cache & Consensus Early-Stopping
- **Directory:** `multi-agent-debate-kv-broadcast/`
- **Audit Section(s):** Wave 34 — Multi-Agent Inference & Verification Ensembles
- **Verification Contract:** `python3 multi-agent-debate-kv-broadcast/verify.py` (`PASS`)
- **Last Updated:** Wave 34 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `SharedPrefixMulticastKV`** | `[PROMISING]` | **34.39x** token reduction (471,040 $\to$ 13,696) & **26.17x** KV HBM reduction (24.13 $\to$ 0.92 GB) | Exact FP64 (`max_abs_err = 4.44e-16`) | Zero-copy shared prefix page-table multicast + exact online LSE attention merge |
| **Algo 2: `SPRTConsensusEarlyStop`** | `[PROMISING]` | **47.41x** token reduction (471,040 $\to$ 9,935), **27.09x** KV HBM reduction, **2.26x** fewer agent evals | 100.0% parity (`99.95%` acc at $\delta=0.01$) | Hoeffding-calibrated margin stopping halts early on easy consensus while preserving hard-query accuracy |
| **F1: `NaiveIndependentDebate`** | `[NOT PROMISING]` | **471,040** tokens & **24.13 GB** KV HBM per query ($A=16, R=4, P=4096$) | Exact reference | $A\times$ redundant prompt/transcript prefill and KV duplication every round |
| **F2: `UncalibratedFixedMajorityEarlyStop`** | `[NOT PROMISING]` | **11.60%** accuracy drop (`88.35%` vs `99.95%` full ensemble; `88.40%` parity) | Inexact / fails | Stopping on raw 2-1 majority at $k=3$ without confidence margin fails on hard queries ($p \le 0.65$) |
| **F3: `NaiveTranscriptConcatBroadcast`** | `[NOT PROMISING]` | **111,616** tokens (**8.15x** vs Algo 1) & **1.63 GB** KV HBM | Exact | Quadratic $O(R^2 A G)$ verbatim transcript accumulation across rounds |

## Reusable Verified Primitives (For Other Problems)
- **`SharedPrivateOnlineLSEMerge`**: Exact FP64 FlashDecoding-style online log-sum-exp merge combining a single read-only multicast shared-prefix KV block with per-agent private KV blocks (`multicast_kv_attention` in `multi-agent-debate-kv-broadcast/simulator.py`, Lean 4 `online_lse_numerator_linear_merge` & `multicast_kv_memory_strict_reduction`).
- **`HoeffdingConsensusLockInStopper`**: Sequential margin stopping rule $|2\sum X_i - n| \ge \sqrt{2 n \ln(2/\delta)}$ paired with exact majority lock-in $v_1 > v_2 + r_{\text{rem}}$ (`simulate_consensus_early_stopping`, Lean 4 `majority_lock_in_unbeatable` & `unanimous_half_plus_one_lock_in`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F1 — Independent per-agent prefill and KV-cache allocation for every round of multi-agent debate.
  - **`breaks_at`:** $A \ge 8, R \ge 3, P \ge 2048$ (at $A=16, R=4, P=4096$, consumes 471,040 tokens and 24.13 GB KV HBM per single query, $34.39\times$–$47.41\times$ worse than multicast + early-stop).
  - **`salvage`:** Exact dense attention reference for parity unit-testing of multicast kernels.
  - **`closeness`:** Only acceptable when $A \le 2$ and $P \le 256$.
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — Uncalibrated fixed-majority early stopping (halting as soon as raw majority is reached at $k=3$ agents).
  - **`breaks_at`:** Hard-query single-agent accuracy $p \le 0.65$ (at 30% hard queries $p=0.62$, incurs 11.60% error inflation: 88.35% vs 99.95% full ensemble).
  - **`salvage`:** Sequential streaming evaluation loop; replacing raw majority with the Hoeffding margin $\sqrt{2n\ln(2/\delta)}$ restores 100.0% parity.
  - **`closeness`:** Only safe on trivial queries where single-agent accuracy $p \ge 0.98$.
- **`kind`:** `regime_inversion`
  - **`strategy`:** F3 — Sharing the initial prompt KV but broadcasting full verbatim transcripts across all $R$ rounds without summary compression.
  - **`breaks_at`:** $R \ge 4, A \ge 8, G \ge 128$ (quadratic $\frac{R(R-1)}{2}AG$ growth reaches 111,616 tokens and 1.63 GB KV, $8.15\times$ worse than Algo 1).
  - **`salvage`:** Single-copy prompt KV sharing remains valid; pair with fixed-budget compressed summary broadcast $U \ll A \cdot G$.
  - **`closeness`:** Only viable for $R \le 2$ rounds with very short outputs ($G \le 32$).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `SharedPrefixMulticastKV` to heterogeneous multi-model debate ensembles using cross-model latent KV projection adapters.
- [ ] Integrate `SPRTConsensusEarlyStop` with dynamic speculative decoding trees for sub-second verification ensembles.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 34 (Multi-Agent Debate Multicast KV):** `[Empirical Note — Promising]` `SharedPrefixMulticastKV` + `SPRTConsensusEarlyStop` achieves `34.39x–47.41x` token reduction and `26.17x–27.09x` KV HBM reduction vs independent multi-agent debate with exact FP64 attention parity (`4.44e-16`) and `100.0%` consensus parity (`multi-agent-debate-kv-broadcast/`, 10 Lean 4.36.0 theorems).
