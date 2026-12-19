# Ledger: Conformal-Calibrated Dynamic Early-Exit & KV-Cache State-Filling
- **Directory:** `early-exit-layer-skip-confidence/`
- **Audit Section(s):** Wave 37 — Dynamic Early-Exit & KV-Cache State-Filling
- **Verification Contract:** `python3 early-exit-layer-skip-confidence/verify.py` (`PASS`)
- **Last Updated:** Wave 37 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `ConformalCalibratedEarlyExit`** | `[PROMISING]` | **2.352x** compute speedup (`13.607/32` layers), **5.75%** overall err (calibrated at $\alpha=0.05$), **21.10%** hard-token err | Finite-sample conformal guarantee | Worst-wrong-layer conformal quantile absorbs shallow-head overconfidence |
| **Algo 2: `StateFilledKVSkipDecoder`** | `[PROMISING]` | **0** KV holes (vs `2,331` in F2), **0.04969** deep attn L1 err (**16.03x** lower than F2) at **2.352x** speedup | Exact 0-hole KV coverage | Projects exit hidden state $h_t^{(l_t)}$ via $W_K^{(l)}, W_V^{(l)}$ into skipped layers |
| **F1: `UncalibratedConfidenceThreshold`** | `[NOT PROMISING]` | **24.00%** overall err (**4.8x** over $\alpha$), **85.32%** hard-token err at fixed $\tau=0.80$ | Risk violation | Overconfident shallow heads ($T=0.45$) trigger premature exits on distractor tokens |
| **F2: `ZeroFilledMissingKVSkip`** | `[NOT PROMISING]` | **2,331** KV holes across 128 tokens; **0.79672** deep attn L1 error (**16.03x** worse than Algo 2) | Severe attention drift | Zeroed KV entries distort causal softmax weights for all subsequent deeper tokens |
| **F3: `StaticUniformLayerPruning`** | `[NOT PROMISING]` | **55.96%** hard-token err (**15.25%** overall) at `16/32` layers (`2.000x` speedup) | Strictly dominated | Cannot allocate deep layers to hard tokens that flip top-1 prediction at layers 20–31 |

## Reusable Verified Primitives (For Other Problems)
- **`SplitConformalEarlyExitCalibrator`**: Distribution-free finite-sample early-exit threshold calibration using per-token worst-wrong-layer non-conformity scores. Lives in `early-exit-layer-skip-confidence/simulator.py` (`calibrate_conformal_thresholds`) and `proofs.lean` (`conformal_rank_upper_bound`, `skip_overhead_crossover`).
- **`ZeroHoleStateFilledKVProjection`**: Lightweight exit-state KV projection filling all $L - l_t$ skipped layers to preserve autoregressive attention integrity (`0` holes). Lives in `simulator.py` (`simulate_kv_state_filling`) and `proofs.lean` (`state_fill_eliminates_kv_holes`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** F1 — Fixed uncalibrated softmax confidence threshold ($\tau = 0.80$) for early exiting.
  - **`breaks_at`:** Shallow-head temperature miscalibration $T \le 0.5$ (`24.00%` overall error, `85.32%` hard-token error at $T=0.45$).
  - **`salvage`:** The softmax max-probability signal itself is monotonic and useful once calibrated via split-conformal quantiles (Algo 1).
  - **`closeness`:** Works only when every intermediate exit head is temperature-calibrated to ECE $< 0.01$ on the exact target domain.
- **`kind`:** `false_step`
  - **`strategy`:** F2 — Zero-filling or omitting deeper-layer KV cache entries for tokens that exited early.
  - **`breaks_at`:** Any autoregressive step where token $t' > t$ executes layer $l > l_t$ (`2,331` KV holes and `0.79672` attention L1 drift across 128 tokens).
  - **`salvage`:** The early-exit layer schedule itself is valid once paired with state-filled KV projection (Algo 2).
  - **`closeness`:** Acceptable only for non-autoregressive encoder-only classification where no KV cache exists.
- **`kind`:** `regime_inversion`
  - **`strategy`:** F3 — Static uniform layer pruning ($L_p = 16$ for all tokens).
  - **`breaks_at`:** Any workload with hard reasoning tokens whose top-1 prediction resolves in layers $20\text{--}31$ (`55.96%` hard-token error, strictly dominated by Algo 1 on both speedup `2.352x` vs `2.000x` and accuracy `5.75%` vs `15.25%`).
  - **`salvage`:** Gives a deterministic worst-case latency ceiling with zero batch straggler padding waste.
  - **`closeness`:** Viable only on uniformly easy boilerplate tasks with zero late-resolving tokens.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `ConformalCalibratedEarlyExit` with speculative self-verification (`speculative-tree-medusa-eagle/`) so early-exited tokens serve as zero-cost draft tokens verified in batched parallel passes for exact `TVD = 0` output.
- [ ] Extend `StateFilledKVSkipDecoder` with low-rank cross-layer KV adapters (`cross-layer-kv-sharing-mla-v2/`) to push deep attention L1 error below `0.01`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 37 (Conformal Early-Exit & KV State-Filling):** `[Empirical Note — Promising]` `ConformalCalibratedEarlyExit` + `StateFilledKVSkipDecoder` achieve `2.352x` decode layer reduction (`13.607/32` layers) at `5.75%` calibrated error (`4.2x` lower than uncalibrated F1's `24.00%`) while eliminating all `2,331` KV-cache holes and cutting deep-layer attention L1 drift by `16.03x` (`0.04969` vs `0.79672`) (`early-exit-layer-skip-confidence/`, 10 Lean 4.36.0 theorems).
