# Ledger: Zero-Perplexity Cryptographic Token Watermarking & Paraphrase-Resilient Detection
- **Directory:** `cryptographic-watermark-detect-opt/`
- **Audit Section(s):** Wave 42 — Cryptographic Token Watermarking & Exact Statistical Detection
- **Verification Contract:** `python3 cryptographic-watermark-detect-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 42 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `EditResilient-GumbelMax-Watermark`** | `[PROMISING]` | Exact zero distortion (`TVD = 5.10e-16`, `0.00%` PPL inflation); **86.67% TPR** at $p < 10^{-4}$ under 30% paraphrasing (incl. indels), **0.00% null FPR** | Exact (`TVD = 0`, exact Erlang/Gamma union bound) | Cyclic PRF avoids $k$-gram edit amplification; block-segmented shift DP absorbs local indels with finite union-bound path count $L_{\mathrm{key}}(2b+1)^{B-1}$ |
| **Algo 2: `EntropyGated-BlockSync-Watermark`** | `[PROMISING]` | Raises 30%-paraphrase TPR to **90.00%** (`0.00%` null FPR) and cuts min tokens to $p < 10^{-6}$ under 40% paraphrasing by **2.45x** (`108 -> 44` tokens) | Exact (`TVD = 0`, exact Gamma tail on active set) | Dropping low-entropy boilerplate ($H < 0.8$ bits) removes zero-signal variance from the null Gamma sum |
| **F1: `KGW-LogitBias-HighDelta`** | `[NOT PROMISING]` | Mean **TVD = 0.4796**, **+91.86% perplexity inflation** at $\delta = 4.0, \gamma = 0.25$ | Exact analytical | Directly distorts next-token probabilities; unusable for zero-perplexity quality-critical deployments |
| **F2: `ContextHash-ZeroPPL-NoSync`** | `[NOT PROMISING]` | Survival collapses to $0.75^5 = \mathbf{23.73\%}$ under 25% substitutions, crushing TPR to **30.00%** at $p < 10^{-4}$ | Exact Monte Carlo ($40$ trials) | Each edit corrupts $k+1=5$ consecutive PRF hashes; desynchronizes completely under paraphrasing |

## Reusable Verified Primitives (For Other Problems)
- **`BlockSegmentedErlangDetector`**: Exact finite-sample $\mathrm{Gamma}(n,1)$ tail detector with finite block-alignment path count $M = L_{\mathrm{key}}(2b+1)^{B-1}$ guaranteeing provable family-wise FPR control without Monte Carlo permutation overhead. Lives in `cryptographic-watermark-detect-opt/simulator.py` and `proofs.lean` (`cyclic_shift_union_bound_validity`, `banded_dp_alignment_covers_true_edits`).
- **`EntropyGatedVarianceFilter`**: Neyman-Pearson low-entropy token filter ($H < \tau_H$) that strictly lowers null variance while preserving shift-aligned watermark signal. Lives in `simulator.py` (`detect_entropy_gated_blocksync`) and `proofs.lean` (`entropy_gating_strict_null_variance_reduction`, `neyman_pearson_weighted_snr_dominance`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F1 — KGW red-green list logit biasing ($\delta = 4.0, \gamma = 0.25$) to embed detectable token bias.
  - **`breaks_at`:** Any $\delta \ge 2.0$ on mid/high-entropy text: at $\delta = 4.0$, mean TVD hits `0.4796` and perplexity inflates by `+91.86%` (proven strictly nonzero for all $q_G > p_G$ in `kgw_logit_bias_strict_distortion`).
  - **`salvage`:** Cryptographic PRF hashing per token remains reusable when paired with distortion-free Exponential-Minimum sampling instead of logit biasing.
  - **`closeness`:** Only viable when severe quality degradation is acceptable or $\delta < 0.5$ on very long ($>1000$ token) unedited documents.
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — Zero-perplexity Exponential-Minimum watermarking keyed by hash of the previous $k=4$ tokens without shift-invariant synchronization.
  - **`breaks_at`:** Paraphrase/edit rate $\rho \ge 0.20$ with $k \ge 4$: single edits corrupt $k+1=5$ hashes, dropping intact token survival to $(1-0.25)^5 = 23.73\%$ and detection TPR to `30.00%` (`context_hash_survival_collapse_concrete`).
  - **`salvage`:** Exponential-Minimum sampling itself (`TVD = 0`) is exact and directly reused in Algo 1 and Algo 2 when keyed by a cyclic position stream instead of $k$-gram history.
  - **`closeness`:** Only works on verbatim unedited copy-paste outputs ($\rho < 0.05$) or with $k=1$ short windows (which still fail under insertions/deletions).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `EntropyGated-BlockSync-Watermark` with adaptive continuous Neyman-Pearson weights $w_t = f(H_t)$ using saddlepoint/Chernoff bounds for weighted Erlang sums.
- [ ] Evaluate semantic-level LLM paraphrasing with BPE tokenizer boundary shifts.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 42 (Cryptographic Token Watermarking):** `[Empirical Note — Promising]` `EditResilient-GumbelMax-Watermark` and `EntropyGated-BlockSync-Watermark` achieve exact zero perplexity distortion (`TVD < 1e-14`, `0.00%` PPL inflation) with `86.67%–90.00%` TPR at $p < 10^{-4}$ under 30% paraphrasing (incl. indels, `0.00%` null FPR) and a `2.45x` reduction in tokens-to-detect (`108 -> 44` at $p < 10^{-6}$), falsifying high-$\delta$ KGW logit bias (`+91.86%` PPL inflation) and $k=4$ context-hashed sampling (`30.0%` TPR at 25% subs) (`cryptographic-watermark-detect-opt/`, 10 Lean 4.36.0 theorems).
